import re
from functools import lru_cache
from urllib.parse import quote, urlsplit

import requests
from bs4 import BeautifulSoup

ENTITY_IRI = "http://www.wikidata.org/entity/"
DIRECT_IRI = "http://www.wikidata.org/prop/direct/"
HAS_PREDICATE = "http://qlever.cs.uni-freiburg.de/builtin-functions/has-predicate"
WIKIPEDIA = "https://en.wikipedia.org/wiki/"
QID = re.compile(r"Q[1-9][0-9]*")
PID = re.compile(r"P[1-9][0-9]*")
PREFIXES = f"""
PREFIX wd: <{ENTITY_IRI}>
PREFIX wdt: <{DIRECT_IRI}>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX schema: <http://schema.org/>
PREFIX wikibase: <http://wikiba.se/ontology#>
"""


class QLeverQueryError(RuntimeError):
    pass


def _id_from_iri(term, prefix, pattern):
    value = term["value"]
    if term["type"] == "uri" and value.startswith(prefix):
        identifier = value[len(prefix):]
        if pattern.fullmatch(identifier):
            return identifier
    return None


class QLeverWikidataClient:
    def __init__(self, endpoint):
        if not endpoint or not endpoint.strip():
            raise ValueError("Set --qlever-endpoint or TOG_QLEVER_ENDPOINT for graph mode.")
        self.endpoint = endpoint.strip()
        url = urlsplit(self.endpoint)
        if (
            url.scheme not in {"http", "https"} or not url.hostname or url.fragment
            or any(char.isspace() for char in self.endpoint)
        ):
            raise ValueError("QLever endpoint must be a complete HTTP(S) SPARQL URL.")
        url.port  # Validate the port number.
        self.session = requests.Session()
        self._property_labels = {}

    def _select(self, operation, query, required):
        try:
            response = self.session.post(
                self.endpoint,
                data={"query": PREFIXES + query},
                headers={"Accept": "application/sparql-results+json"},
                timeout=30,
            )
            response.raise_for_status()
        except requests.RequestException as error:
            raise QLeverQueryError(f"QLever {operation} failed: {error}") from error

        try:
            rows = response.json()["results"]["bindings"]
            if not isinstance(rows, list):
                raise TypeError("bindings must be a list")
            for row in rows:
                if not isinstance(row, dict) or required not in row:
                    raise TypeError(f"expected a binding for {required}")
                for term in row.values():
                    if not isinstance(term, dict) or not all(
                        isinstance(term.get(key), str) for key in ("type", "value")
                    ):
                        raise TypeError("each RDF term must have a type and value")
        except (ValueError, TypeError, KeyError) as error:
            raise QLeverQueryError(
                f"QLever {operation} returned invalid SPARQL JSON from {self.endpoint}."
            ) from error
        return rows

    def test_connection(self):
        rows = self._select("connection check", "SELECT ?ok WHERE { BIND(1 AS ?ok) }", "ok")
        if not rows or rows[0]["ok"]["value"] != "1":
            raise QLeverQueryError(f"Unexpected QLever connection check result from {self.endpoint}.")

    def _labels(self, identifiers, *, properties=False):
        identifiers = list(dict.fromkeys(identifiers))
        pattern = PID if properties else QID
        terms = " ".join(f"wd:{identifier}" for identifier in identifiers if pattern.fullmatch(identifier))
        labels = {identifier: identifier for identifier in identifiers}
        if not terms:
            return labels

        property_type = "OPTIONAL { ?item wikibase:propertyType ?kind . }" if properties else ""
        selected = "?item ?label ?kind" if properties else "?item ?label"
        rows = self._select("label lookup", f"""
            SELECT {selected} WHERE {{
                VALUES ?item {{ {terms} }}
                OPTIONAL {{
                    ?item rdfs:label ?label .
                    FILTER(LANG(?label) IN ("en", "mul"))
                }}
                {property_type}
            }}
        """, "item")
        english = set()
        for row in rows:
            identifier = _id_from_iri(row["item"], ENTITY_IRI, pattern)
            if identifier not in labels:
                continue
            if row.get("kind", {}).get("value") == "http://wikiba.se/ontology#ExternalId":
                # The old graph kept external identifiers outside of traversal.
                del labels[identifier]
                continue
            label = row.get("label")
            if label and label.get("xml:lang") == "en":
                labels[identifier] = label["value"]
                english.add(identifier)
            elif label and label.get("xml:lang") == "mul" and identifier not in english:
                labels[identifier] = label["value"]
        return labels

    def entity_labels(self, qids):
        return self._labels(qids)

    def _predicates(self, pattern):
        rows = self._select("relation lookup", f"""
            SELECT DISTINCT ?predicate WHERE {{
                {pattern}
                FILTER(STRSTARTS(STR(?predicate), "{DIRECT_IRI}"))
            }}
        """, "predicate")
        pids = (_id_from_iri(row["predicate"], DIRECT_IRI, PID) for row in rows)
        return sorted({pid for pid in pids if pid})

    @lru_cache(maxsize=1024)
    def relations(self, qid):
        # The input entity is the head of outgoing edges and the tail of incoming edges.
        if not QID.fullmatch(qid):
            return {"head": [], "tail": []}
        outgoing = self._predicates(f"wd:{qid} <{HAS_PREDICATE}> ?predicate .")
        if not outgoing:
            outgoing = self._predicates(f"wd:{qid} ?predicate ?value .")
        incoming = self._predicates(f"""
            ?source ?predicate wd:{qid} .
            FILTER(STRSTARTS(STR(?source), "{ENTITY_IRI}Q"))
        """)
        missing = (set(outgoing) | set(incoming)) - self._property_labels.keys()
        if missing:
            labels = self._labels(sorted(missing), properties=True)
            self._property_labels.update({pid: labels.get(pid) for pid in missing})
        return {
            direction: [
                {"pid": pid, "label": self._property_labels[pid]}
                for pid in pids if self._property_labels[pid] is not None
            ]
            for direction, pids in (("head", outgoing), ("tail", incoming))
        }

    def neighbors(self, qid, pids, outgoing):
        if not QID.fullmatch(qid):
            return [], []
        predicates = " ".join(f"wdt:{pid}" for pid in pids if PID.fullmatch(pid))
        if not predicates:
            return [], []
        pattern = f"wd:{qid} ?predicate ?neighbor" if outgoing else f"?neighbor ?predicate wd:{qid}"
        rows = self._select("neighbor lookup", f"""
            SELECT DISTINCT ?neighbor WHERE {{
                VALUES ?predicate {{ {predicates} }}
                {pattern} .
            }}
        """, "neighbor")
        qids = set()
        values = set()
        for row in rows:
            term = row["neighbor"]
            identifier = _id_from_iri(term, ENTITY_IRI, QID)
            if identifier:
                qids.add(identifier)
            elif outgoing and term["type"] in {"literal", "typed-literal"}:
                if term.get("xml:lang") in {None, "en", "mul"}:
                    values.add(term["value"])
            elif outgoing and term["type"] == "uri":
                if not term["value"].startswith("http://www.wikidata.org/.well-known/genid/"):
                    values.add(term["value"])
        return sorted(qids), sorted(values)

    def wikipedia_sitelink(self, qid):
        if not QID.fullmatch(qid):
            return None
        rows = self._select("Wikipedia sitelink lookup", f"""
            SELECT ?article WHERE {{
                ?article schema:about wd:{qid} .
                FILTER(STRSTARTS(STR(?article), "{WIKIPEDIA}"))
            }}
            ORDER BY ?article
            LIMIT 1
        """, "article")
        if rows:
            article = rows[0]["article"]
            if article["type"] == "uri" and article["value"].startswith(WIKIPEDIA):
                return article["value"]
        return None

    def get_wikipedia_page(self, entity, section=None):
        name, qid = entity.get("name"), entity.get("id", "")
        if name and name not in {qid, "Not Found!", "N/A"}:
            url = WIKIPEDIA + quote(name.replace(" ", "_"), safe="")
        else:
            url = self.wikipedia_sitelink(qid)
        if not url:
            return "Not Found!"

        try:
            print("wikipedia_url  " + url)
            response = requests.get(url, headers={"Connection": "close"}, timeout=180)
            response.raise_for_status()
        except requests.RequestException as error:
            print(f"Error fetching Wikipedia page: {error}")
            return "Not Found!"

        soup = BeautifulSoup(response.content, "html.parser")
        content_div = soup.find("div", {"id": "bodyContent"})
        if content_div is None:
            return "Not Found!"
        for element in content_div.find_all(["script", "style"]):
            element.decompose()
        if section:
            header = content_div.find(lambda tag: tag.name == "h2" and section in tag.get_text())
            if header is None:
                return f"Section '{section}' not found."
            elements = header.find_next_siblings()
        else:
            elements = content_div.find_all(recursive=False)

        content = []
        for element in elements:
            if element.name == "h2":
                break
            content.append(element.get_text())
        return "".join(content).strip()

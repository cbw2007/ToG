import os
import re
import time
from functools import lru_cache
from urllib.parse import quote, urlsplit

import requests
from bs4 import BeautifulSoup

WIKI_MIN_INTERVAL = float(os.getenv("TOG_WIKI_MIN_INTERVAL", "1.5"))  # seconds between wiki API calls
_WIKI_SESSION = None
_WIKI_LAST_CALL = [0.0]
_WIKI_PROXY_IDX = [0]  # round-robin position into TOG_WIKI_PROXIES
_WIKI_MISSING_TITLES = set()  # titles the API definitively reported missing (per process)
_WIKI_PREFETCH = {}  # entity key -> (text_or_None, definitive), filled by prefetch()


def _wiki_get(url, params, timeout):
    """Shared Wikipedia/Wikidata HTTP access: keep-alive session, pacing between
    calls, and retry with backoff on 429/5xx (everything else fails fast).
    Set TOG_WIKI_PROXIES to a comma-separated proxy list; every attempt rotates
    to the next proxy so 429 retries land on a different egress node."""
    global _WIKI_SESSION
    if _WIKI_SESSION is None:
        _WIKI_SESSION = requests.Session()
        _WIKI_SESSION.headers["User-Agent"] = \
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"
    proxies_list = [p.strip() for p in os.getenv("TOG_WIKI_PROXIES", "").split(",") if p.strip()]
    if not proxies_list:
        single = os.getenv("TOG_WIKI_PROXY")
        if single:
            proxies_list = [single]
    last_error = None
    for attempt in range(4):
        pause = WIKI_MIN_INTERVAL - (time.monotonic() - _WIKI_LAST_CALL[0])
        if pause > 0:
            time.sleep(pause)
        if proxies_list:
            proxy = proxies_list[_WIKI_PROXY_IDX[0] % len(proxies_list)]
            _WIKI_PROXY_IDX[0] += 1
            proxies = {"http": proxy, "https": proxy}
        else:
            proxies = None
        try:
            _WIKI_LAST_CALL[0] = time.monotonic()
            response = _WIKI_SESSION.get(url, params=params, timeout=timeout, proxies=proxies)
            if response.status_code == 429 or response.status_code >= 500:
                last_error = requests.HTTPError(f"HTTP {response.status_code}", response=response)
            else:
                response.raise_for_status()
                return response
        except requests.RequestException as error:
            last_error = error
        if attempt < 3:
            time.sleep([5, 15, 30][attempt])
    raise last_error


def _clean_extract(page):
    if page.get("missing") or page.get("invalid"):
        return None, True
    extract = (page.get("extract") or "").strip()
    # one blank line per paragraph so split_paragraphs keeps the blocks apart
    extract = "\n\n".join(line.strip() for line in extract.splitlines() if line.strip())
    return (extract or None), True


def _match_pages(payload, request_titles):
    """Attribute batched extracts responses back to the requested titles, following
    the normalized/redirects chains the API reports."""
    query = payload.get("query", {})
    chain = {}
    for item in query.get("normalized", []) + query.get("redirects", []):
        chain[item["from"]] = item["to"]

    def resolve(title):
        seen = set()
        while title in chain and title not in seen:
            seen.add(title)
            title = chain[title]
        return title

    pages = {page.get("title"): page for page in query.get("pages", {}).values()}
    out = {}
    for name in request_titles:
        page = pages.get(resolve(name.replace("_", " ")))
        if page is None:
            page = pages.get(resolve(name))
        if page is None:
            out[name] = (None, False)  # cannot attribute -> not definitive
        else:
            out[name] = _clean_extract(page)
    return out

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
        try:
            rows = self._select("neighbor lookup", f"""
                SELECT DISTINCT ?neighbor WHERE {{
                    VALUES ?predicate {{ {predicates} }}
                    {pattern} .
                }}
                LIMIT 2000
            """, "neighbor")
        except QLeverQueryError as error:
            # Service-level failure (timeout, malformed body, pathological fan-out):
            # treat as no candidates, like an empty result.
            print(f"QLever neighbor lookup failed, continuing with no candidates: {error}")
            return [], []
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
        key = name or qid
        if key and key in _WIKI_PREFETCH:
            text, definitive = _WIKI_PREFETCH[key]
            if text:
                return text
            if definitive:
                if name:
                    _WIKI_MISSING_TITLES.add(name)
                return "Not Found!"
            # non-definitive prefetch outcome: retry through the single path
        return self._fetch_entity_page(name, qid)

    def _fetch_entity_page(self, name, qid):
        if name and name not in {qid, "Not Found!", "N/A"} and name in _WIKI_MISSING_TITLES:
            return "Not Found!"
        definitive_miss = False
        if name and name not in {qid, "Not Found!", "N/A"}:
            text, definitive = self._fetch_extract(name)
            if text:
                return text
            definitive_miss = definitive
        if qid:
            title, sitelink_definitive = self._sitelink_title(qid)
            if title and title not in _WIKI_MISSING_TITLES:
                text, definitive = self._fetch_extract(title)
                if text:
                    return text
                definitive_miss = definitive_miss and definitive
            elif not title:
                definitive_miss = definitive_miss and sitelink_definitive
        if definitive_miss and name:
            _WIKI_MISSING_TITLES.add(name)
        return "Not Found!"

    def prefetch(self, entities):
        """Resolve page leads for many entities with batched API calls (20 titles
        per extracts request, 50 QIDs per wbgetentities request). Results feed
        get_wikipedia_page; content semantics match one-by-one fetching exactly."""
        todo = []
        for entity in entities:
            name, qid = entity.get("name"), entity.get("id", "")
            key = name or qid
            if not key or key in _WIKI_PREFETCH or (name and name in _WIKI_MISSING_TITLES):
                continue
            if name in {qid, "Not Found!", "N/A"}:
                name = None
            todo.append((key, name, qid))
        if not todo:
            return
        names = list(dict.fromkeys(n for _k, n, _q in todo if n))
        name_result = {}
        for start in range(0, len(names), 20):
            name_result.update(self._fetch_extract_batch(names[start:start + 20]))
        qids = list(dict.fromkeys(q for _k, n, q in todo
                                 if q and (n is None or name_result.get(n, (None, False))[0] is None)))
        sitelinks = {}
        for start in range(0, len(qids), 50):
            sitelinks.update(self._sitelink_titles(qids[start:start + 50]))
        titles = list(dict.fromkeys(
            t for t in (sitelinks.get(q, (None, False))[0] for q in qids) if t
            and t not in name_result and t not in _WIKI_MISSING_TITLES))
        title_result = {}
        for start in range(0, len(titles), 20):
            title_result.update(self._fetch_extract_batch(titles[start:start + 20]))
        for key, name, qid in todo:
            text, definitive = None, True
            if name and name in name_result:
                text, definitive = name_result[name]
            if text is None and qid and qid in sitelinks:
                title, sitelink_definitive = sitelinks[qid]
                if title:
                    second_text, second_definitive = \
                        title_result.get(title) or name_result.get(title, (None, False))
                    text = second_text
                    definitive = definitive and second_definitive
                else:
                    definitive = definitive and sitelink_definitive
            _WIKI_PREFETCH[key] = (text, definitive)

    def _fetch_extract_batch(self, titles):
        out = {}
        try:
            for title in titles:
                print("wikipedia_url  " + WIKIPEDIA + quote(title.replace(" ", "_"), safe=""))
            params = {"action": "query", "prop": "extracts", "explaintext": 1,
                      "exintro": 1, "redirects": 1, "format": "json", "exlimit": 20,
                      "titles": "|".join(titles)}
            response = _wiki_get("https://en.wikipedia.org/w/api.php", params, 180)
            out.update(_match_pages(response.json(), titles))
        except (requests.RequestException, ValueError) as error:
            print(f"Error fetching Wikipedia pages ({len(titles)}): {error}")
        for title in titles:
            out.setdefault(title, (None, False))
        return out

    def _sitelink_titles(self, qids):
        """Canonical enwiki titles for QIDs via the Wikidata API (the local QLever
        truthy index carries no article sitelinks). Returns qid -> (title, definitive)."""
        out = {}
        try:
            response = _wiki_get(
                "https://www.wikidata.org/w/api.php",
                {"action": "wbgetentities", "ids": "|".join(qids), "props": "sitelinks",
                 "sites": "enwiki", "format": "json"}, 60)
            entities = response.json().get("entities", {})
            for qid in qids:
                title = entities.get(qid, {}).get("sitelinks", {}).get("enwiki", {}).get("title")
                out[qid] = (title, True)
        except (requests.RequestException, ValueError) as error:
            print(f"Error resolving sitelinks ({len(qids)}): {error}")
        for qid in qids:
            out.setdefault(qid, (None, False))
        return out

    def _fetch_extract(self, title):
        return self._fetch_extract_batch([title]).get(title, (None, False))

    def _sitelink_title(self, qid):
        return self._sitelink_titles([qid]).get(qid, (None, False))

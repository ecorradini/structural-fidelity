"""data.py -- public multiplex dataset loaders + downloaders.

Already-present:
  - CS-Aarhus social multiplex (5 layers, 61 dept members) -- CoMuNe Lab.

Downloaded on demand (cached under experiments/data/<name>_raw/):
  - Lazega Law Firm (3 layers: advice, friendship, co-work; 71 lawyers) with
    rich node attributes (status, gender, office, seniority, age, practice,
    law school) -- CoMuNe Lab.
  - EU Air Transportation (37 airline layers, 450 European airports) -- CoMuNe.
  - FAO Trade (364 commodity layers, 214 countries) -- CoMuNe Lab. (Large; the
    loader subsets to the top-N densest layers by default.)

All from Manlio De Domenico's CoMuNe Lab repository
(https://manliodedomenico.com/data/). Edge format is uniform:
    layerID nodeID nodeID weight   (undirected; we drop self-loops).
Layer/node label files: `<name>_layers.txt`, `<name>_nodes.txt`.

Sources / citations documented in DATASET_SOURCES below and LIB_NOTES.md.
"""
import os
import zipfile
import urllib.request
import networkx as nx

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.normpath(os.path.join(HERE, "..", "..", "data"))

DATASET_SOURCES = {
    "aarhus": {
        "url": "https://manliodedomenico.com/data/CS-Aarhus_Multiplex_Social.zip",
        "name": "CS-Aarhus_Multiplex_Social",
        "citation": "Magnani, Micenkova & Rossi (2013), CS-Aarhus social multiplex; "
                    "De Domenico et al. CoMuNe Lab.",
        "layers": 5, "nodes": 61,
    },
    "lazega": {
        "url": "https://manliodedomenico.com/data/Lazega-Law-Firm_Multiplex_Social.zip",
        "name": "Lazega-Law-Firm_Multiplex_Social",
        "citation": "Lazega (2001) The Collegial Phenomenon; Snijders et al.; "
                    "De Domenico et al. CoMuNe Lab.",
        "layers": 3, "nodes": 71,
    },
    "euair": {
        "url": "https://manliodedomenico.com/data/EUAir_Multiplex_Transport.zip",
        "name": "EUAir_Multiplex_Transport",
        "citation": "Cardillo et al. (2013) Sci. Rep., European air transport "
                    "multiplex; De Domenico et al. CoMuNe Lab.",
        "layers": 37, "nodes": 450,
    },
    "fao": {
        "url": "https://manliodedomenico.com/data/FAO_Multiplex_Trade.zip",
        "name": "FAO_Multiplex_Trade",
        "citation": "De Domenico et al. (2015) Nat. Commun.; FAO trade multiplex; "
                    "CoMuNe Lab.",
        "layers": 364, "nodes": 214,
    },
}

# Optional fallback mirrors (Netzschleuder names) for documentation; CoMuNe is primary.
FALLBACK_URLS = {
    "aarhus": ["https://networks.skewed.de/net/cs_aarhus"],
    "lazega": ["https://networks.skewed.de/net/law_firm"],
    "euair": ["https://networks.skewed.de/net/eu_airlines"],
    "fao": ["https://networks.skewed.de/net/fao_trade"],
}


# ---------------------------------------------------------------------------
# Download + extract
# ---------------------------------------------------------------------------

def _ensure_downloaded(key, force=False):
    """Download+unzip a CoMuNe dataset into experiments/data/<key>_raw/. Return dir."""
    spec = DATASET_SOURCES[key]
    raw_dir = os.path.join(DATA_DIR, f"{key}_raw")
    dataset_dir = os.path.join(raw_dir, spec["name"], "Dataset")
    if os.path.isdir(dataset_dir) and not force:
        return dataset_dir
    os.makedirs(raw_dir, exist_ok=True)
    zip_path = os.path.join(DATA_DIR, f"{key}_comune.zip")
    if not os.path.exists(zip_path) or force:
        req = urllib.request.Request(spec["url"], headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, open(zip_path, "wb") as out:
            out.write(resp.read())
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(raw_dir)
    if not os.path.isdir(dataset_dir):
        raise RuntimeError(f"expected {dataset_dir} after extracting {key}")
    return dataset_dir


# ---------------------------------------------------------------------------
# Generic CoMuNe multiplex parser
# ---------------------------------------------------------------------------

def _parse_comune(dataset_dir, name, node_attr_cols=None, top_layers=None):
    """Parse a CoMuNe multiplex Dataset/ directory.

    Returns (layers dict {label: nx.Graph}, sorted nodes, node_attrs dict).
    node_attr_cols: optional list of (column_index, attr_name) to attach from
    the nodes file (column 0 is nodeID). top_layers: keep only the N densest
    layers (by edge count) -- used for very large multiplexes (FAO).
    """
    layers_file = os.path.join(dataset_dir, f"{name}_layers.txt")
    nodes_file = os.path.join(dataset_dir, f"{name}_nodes.txt")
    edges_file = os.path.join(dataset_dir, f"{name}_multiplex.edges")

    lab = {}
    with open(layers_file) as f:
        next(f)
        for line in f:
            p = line.split()
            if len(p) >= 2:
                lab[int(p[0])] = p[1]

    node_attrs = {}
    if os.path.exists(nodes_file):
        with open(nodes_file) as f:
            header = next(f).split()
            for line in f:
                p = line.split()
                if not p:
                    continue
                nid = int(p[0])
                attrs = {}
                if node_attr_cols:
                    for col, aname in node_attr_cols:
                        if col < len(p):
                            attrs[aname] = p[col]
                node_attrs[nid] = attrs

    all_nodes = set(node_attrs.keys())
    layer_edges = {lid: [] for lid in lab}
    with open(edges_file) as f:
        for line in f:
            p = line.split()
            if len(p) < 3:
                continue
            lid, u, v = int(p[0]), int(p[1]), int(p[2])
            if lid not in layer_edges:
                continue
            layer_edges[lid].append((u, v))
            all_nodes.add(u); all_nodes.add(v)

    if top_layers is not None:
        kept = sorted(layer_edges, key=lambda k: len(layer_edges[k]),
                      reverse=True)[:top_layers]
    else:
        kept = list(layer_edges.keys())

    nodes = sorted(all_nodes)
    layers = {}
    for lid in kept:
        G = nx.Graph()
        G.add_nodes_from(nodes)
        G.add_edges_from(layer_edges[lid])
        G.remove_edges_from(nx.selfloop_edges(G))
        for nid, attrs in node_attrs.items():
            for k, v in attrs.items():
                if G.has_node(nid):
                    G.nodes[nid][k] = v
        layers[lab[lid]] = G
    return layers, nodes, node_attrs


# ---------------------------------------------------------------------------
# Public loaders
# ---------------------------------------------------------------------------

def load_aarhus():
    """CS-Aarhus social multiplex (5 layers). Returns (layers, nodes)."""
    dd = _ensure_downloaded("aarhus")
    layers, nodes, _ = _parse_comune(dd, "CS-Aarhus")
    return layers, nodes


def load_lazega():
    """Lazega Law Firm (3 layers) with node attributes. Returns (layers, nodes, attrs).

    Node columns: 1 status, 2 gender, 3 office, 4 seniority, 5 age, 6 practice,
    7 law_school. Attached as node attributes (strings).
    """
    dd = _ensure_downloaded("lazega")
    cols = [(1, "status"), (2, "gender"), (3, "office"), (4, "seniority"),
            (5, "age"), (6, "practice"), (7, "law_school")]
    layers, nodes, attrs = _parse_comune(dd, "Lazega-Law-Firm",
                                         node_attr_cols=cols)
    return layers, nodes, attrs


def load_lazega_out_degrees(direction="out"):
    """Per-layer out-degree of every Lazega node in the directed survey data
    (number of colleagues each lawyer named), before the union symmetrization
    applied by load_lazega(); direction="in" gives the number of times each
    lawyer was named. Returns {layer_label: {node: degree}}."""
    dd = _ensure_downloaded("lazega")
    lab = {}
    with open(os.path.join(dd, "Lazega-Law-Firm_layers.txt")) as f:
        next(f)
        for line in f:
            p = line.split()
            if len(p) >= 2:
                lab[int(p[0])] = p[1]
    arcs = {lid: set() for lid in lab}
    with open(os.path.join(dd, "Lazega-Law-Firm_multiplex.edges")) as f:
        for line in f:
            p = line.split()
            if len(p) >= 3 and int(p[0]) in arcs and p[1] != p[2]:
                arcs[int(p[0])].add((int(p[1]), int(p[2])))
    _, nodes, _ = load_lazega()
    out = {}
    for lid, A in arcs.items():
        od = {i: 0 for i in nodes}
        for u, v in A:
            od[u if direction == "out" else v] += 1
        out[lab[lid]] = od
    return out


def load_euair():
    """EU Air Transportation multiplex (37 airline layers). Returns (layers, nodes)."""
    dd = _ensure_downloaded("euair")
    layers, nodes, _ = _parse_comune(dd, "EUAirTransportation")
    return layers, nodes


def load_fao(top_layers=10):
    """FAO trade multiplex; keeps the `top_layers` densest commodity layers.

    Returns (layers, nodes). Default 10 layers to keep it tractable; pass None
    for all 364.
    """
    dd = _ensure_downloaded("fao")
    layers, nodes, _ = _parse_comune(dd, "fao_trade", top_layers=top_layers)
    return layers, nodes


def load_karate():
    """Zachary karate club, attribute 'club' (single-layer sanity target)."""
    return nx.karate_club_graph()


def list_datasets():
    """Return the dataset source/citation registry."""
    return DATASET_SOURCES

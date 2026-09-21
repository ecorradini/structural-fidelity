"""Real-target dataset loaders.

  - CS-Aarhus multiplex (5 layers) from the CoMuNe Lab edge list (downloaded).
  - Zachary karate club from networkx built-in (attribute 'club').
"""
import os
import networkx as nx

HERE = os.path.dirname(os.path.abspath(__file__))
AARHUS_EDGES = os.path.join(
    HERE, "..", "data", "aarhus_raw", "CS-Aarhus_Multiplex_Social",
    "Dataset", "CS-Aarhus_multiplex.edges")
AARHUS_LAYERS = os.path.join(
    HERE, "..", "data", "aarhus_raw", "CS-Aarhus_Multiplex_Social",
    "Dataset", "CS-Aarhus_layers.txt")


def load_aarhus():
    """Return (layers dict {name: nx.Graph}, sorted node list).

    Edge file format: `layerID nodeID nodeID weight`. Undirected.
    All layers built on the shared full node set (1..61).
    """
    # layer id -> label
    lab = {}
    with open(AARHUS_LAYERS) as f:
        next(f)  # header
        for line in f:
            parts = line.split()
            if len(parts) >= 2:
                lab[int(parts[0])] = parts[1]
    # collect edges and node universe
    all_nodes = set()
    layer_edges = {lid: [] for lid in lab}
    with open(AARHUS_EDGES) as f:
        for line in f:
            parts = line.split()
            if len(parts) < 3:
                continue
            lid, u, v = int(parts[0]), int(parts[1]), int(parts[2])
            layer_edges[lid].append((u, v))
            all_nodes.add(u)
            all_nodes.add(v)
    nodes = sorted(all_nodes)
    layers = {}
    for lid, label in lab.items():
        G = nx.Graph()
        G.add_nodes_from(nodes)
        G.add_edges_from(layer_edges[lid])
        G.remove_edges_from(nx.selfloop_edges(G))
        layers[label] = G
    return layers, nodes


def load_karate():
    """Zachary karate club with node attribute 'club' (Mr. Hi / Officer)."""
    G = nx.karate_club_graph()
    # ensure attribute present (networkx sets node attr 'club')
    return G

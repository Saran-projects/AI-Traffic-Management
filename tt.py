import sumolib

net = sumolib.net.readNet("sumo_example_5j/mini5.net.xml")

nodes = ["N1","N2","N3","N4","C"]

def any_edge_of(node):
    nd = net.getNode(node)
    # pick any outgoing edge (preferred)
    if nd.getOutgoing():
        return next(iter(nd.getOutgoing()))
    # fallback: incoming
    if nd.getIncoming():
        return next(iter(nd.getIncoming()))
    return None

for u in nodes:
    for v in nodes:
        if u == v:
            continue
        eu = any_edge_of(u)
        ev = any_edge_of(v)
        if eu is None or ev is None:
            print(u, "→", v, "NO edges at all")
            continue

        path, _ = net.getShortestPath(eu, ev)
        print(u, "→", v, "path exists:", path is not None)

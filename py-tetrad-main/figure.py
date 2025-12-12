import pandas as pd
from causallearn.graph.GeneralGraph import GeneralGraph
from causallearn.graph.GraphNode import GraphNode
from causallearn.graph.Edge import Edge
from causallearn.graph.Endpoint import Endpoint
from causallearn.utils.GraphUtils import GraphUtils
data = pd.read_csv('./xinghua_result_p3.csv')
gene_name = data.columns.tolist()
matrix = data.values
# import pdb
# pdb.set_trace()
A = matrix
directed_edges = {(i, j) for i in range(A.shape[0]) for j in range(A.shape[0]) if A[j, i] == 0 and A[i, j] > 0}
undirected_edges = {(i, j) for i in range(A.shape[0]) for j in range(i + 1, A.shape[0]) if A[j, i] > 0 and A[i, j] > 0}

# nodes = [GraphNode(f'{i}') for i in range(A.shape[0])]   # or, alternatively, use the corresponding var names
nodes = [GraphNode(i) for i in gene_name]

# for index in range(len(selected_gene)):
general_graph = GeneralGraph(nodes=nodes)
for i, j in directed_edges:
    # if index == i or index == j:
    general_graph.add_edge(Edge(nodes[i], nodes[j], Endpoint.TAIL, Endpoint.ARROW))
for i, j in undirected_edges:
    # if index == i or index == j:
    general_graph.add_edge(Edge(nodes[i], nodes[j], Endpoint.TAIL, Endpoint.TAIL))

pyd = GraphUtils.to_pydot(general_graph)
pyd.write_png("/home/gongxu.luo/gene_xinghua/xinghua.pdf")
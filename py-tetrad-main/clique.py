import pandas as pd
import pandas as pd
from utils.logger import LOGGER
from utils.DSU import DSU
from communities.algorithms import bron_kerbosch
import numpy as np
import copy
import os
from StructureLearning.RLCD.LatentGroups import LatentGroups, getLfromLatentGroups
import StructureLearning.RLCD.misc as M
from StructureLearning.RLCD.misc import Independences, Edges, powerset
from StructureLearning.RLCD.Cover import getOrderedVarsString, setLength, setDifference, Cover, pairwiseOverlap, getVars
from itertools import combinations
from utils.GraphDrawer import DotGraph


def getPartition(xvars, Adj, clique_size_thres, direct_mode=False):

    def checkRelationBetweenCliques(clique1, clique2):
        
        common = set.intersection(clique1, clique2)
        if len(common)<2:
            return False
        else:
            return True

    # Adj is pc's result
    partition = []
    communities = bron_kerbosch(abs(Adj), pivot=True) #if c1 subset c2 then it does not output c1
    communities = [x for x in communities if len(x)>=clique_size_thres]

    if direct_mode:
        for clique in communities:
            if len(clique)>=clique_size_thres+1:
                temp = {xvars[i] for i in clique}
                partition.append(temp)
                LOGGER.info(f"Put {temp} with length {len(temp)} into queue")
        return partition
    
    else:
        dsu = DSU(len(communities))
        for i, clique1 in enumerate(communities):
            for j, clique2 in enumerate(communities):
                if i!=j and checkRelationBetweenCliques(clique1, clique2):
                    dsu.union(i, j)

        fa_set = set()
        for i in range(len(communities)):
            fa_set.add(dsu.find(i))
            
        partition = []
        for fa in fa_set:
            cliques = []
            for i in range(len(communities)):
                if dsu.find(i)==fa:
                    cliques.append(communities[i])
            temp = {xvars[i] for i in set.union(*cliques)}
            if len(temp)>=4:
                partition.append(list(temp))
                LOGGER.info(f"Put {temp} with length {len(temp)} into queue")
        
    return partition

data = pd.read_csv('./xinghua_result_p3.csv')
matrix = data.values
matrix[matrix != 0] = 1
communities = bron_kerbosch(abs(matrix), pivot=True)
print(communities)
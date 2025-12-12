import jpype.imports

try:
    jpype.startJVM(classpath=[f"resources/tetrad-current.jar"])
except OSError:
    print("JVM already started")

import pandas as pd
import time
import tools.TetradSearch as ts

data = pd.read_csv('norman.csv')
# data = pd.read_csv("resources/airfoil-self-noise.continuous.txt", sep="\t")
# data = pd.read_csv("resources/sample_lng_data_10_2_1000.txt", sep="\t")
data = data.astype({col: "float64" for col in data.columns})

print(data)

## Make a TetradSearch instance to run searches against. This helps to organize
## the use of Tetrad search algorithms and hides the JPype code for those who
## don't want to deal with it.
search = ts.TetradSearch(data)
search.set_verbose(False)

## Pick the score to use, in this case a continuous linear, Gaussian score.
search.use_sem_bic(penalty_discount=3)
search.use_fisher_z(alpha=0.07)

search.set_forbidden("Frequency", "Attack")

start_time = time.time()
## Run various algorithms and print their results. For now (for compability with R)
print('FGES')
search.run_fges()
adj = search.get_graph_to_matrix()
end_time = time.time()
elapsed_time = end_time - start_time
print(search.get_graph_to_matrix())
print(f'running time is {elapsed_time}')
adj.to_csv('norman_result.csv', index=False)


import numpy as np
import matplotlib.pyplot as plt
import score_classifier as sc
import pandas as pd

# load data
df1 = pd.read_csv('compas_race.csv')
df2 = pd.read_csv('compas_violent_race.csv')

b = df1['outcome'].mean()
a = 1 - b






#### Case 1 ####
# Get optimal TP and FP rates under no constraint.
# compute ROC curve
roc_all = sc.roc_curve(df1)

# compute empirical prob of reoffense
pi_all = df1['outcome'].mean()

# optimize miss-clasification
rate_star = tuple(sc.get_target_eq_odd([roc_all[0][:, :2]], a, b))
print(rate_star)

# get threshold
tau_all = roc_all[1][rate_star]
print(tau_all)

# compute the TP and FP rates across group
rates = {}
attributes = df1['attribute'].unique()
for i in attributes:
    TP = sc.emp_prob(tau_all, df1[(df1['outcome'] == 1) & (df1['attribute'] == i)]['score'])
    FP = sc.emp_prob(tau_all, df1[(df1['outcome'] == 0) & (df1['attribute'] == i)]['score'])
    rates[i] = [TP, FP]
print(rates)


# compute overall accuracy and accuracy across groups





####################################
# Case 2
####################################

# Get optimal TP and FP rates in the equal odds case
# get all ROC curves
hulls = [sc.roc_curve(df1, i)[0][:, :2] for i in attributes]
roc_curves = [sc.roc_curve(df1, i)[0][:, :3] for i in attributes]
maps = [sc.roc_curve(df1, i)[1] for i in attributes]
rate_star = sc.get_target_eq_odd(hulls, a, b)

# get threhsolds across groups
singles = [sc.get_single_threshold(roc_curves[i - 1], rate_star) for i in attributes]

doubles = [sc.get_double_threshold(roc_curves[i - 1], rate_star, maps[i - 1]) for i in attributes]

triples = [sc.get_triple_threshold(roc_curves[i - 1], rate_star, maps[i - 1]) for i in attributes]

# extract single predictor if it exists
# for i, single in enumerate(singles):
#     if single:
#         print(i + 1)
#         print(single)
#     else:
#         print(i + 1)
#         print("no single predictor")

# extract double predictor if it exists
# for i, double in enumerate(doubles):
#     if double:
#         print(i + 1)
#         print(double)
#     else:
#         print(i + 1)
#         print("no double predictor")

# extract triple predictor by applying min rand
# caucasian
# min_rand_T = sc.min_randomness(triples[0], False, 1, df1)
# print(len(min_rand_T))

# tau_cauc_final = sc.min_tau_dist(min_rand_T, False, 1, df1)
# print(tau_cauc_final)


# other


# reverse selction process. minimize distance then randomness










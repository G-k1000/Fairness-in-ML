import numpy as np
import matplotlib.pyplot as plt
import score_classifier as sc
import pandas as pd


# load race data
df1 = pd.read_csv('compas_race.csv')
df2 = pd.read_csv('compas_violent_race.csv')
race_map = {1: 'Other', 2: 'African-American', 3: 'Caucasian', 4: 'Hispanic'}



# plot distribution of score given observation did reoffense.
attributes = sorted(df1['attribute'].unique())
scores = np.arange(1, 11)
pos_out = df1[df1['outcome'] == 1]
plt.figure(figsize=(8, 5))

for attr in attributes:
    sub_attr = pos_out[pos_out['attribute'] == attr]
    y = sc.get_freq(sub_attr)
    plt.plot(scores, y, marker='o', label=f"{race_map[attr]}")

plt.title("Score Distribution Given Reoffense (Y=1)")
plt.xlabel("Score")
plt.ylabel("Probability")
plt.xticks(scores)
plt.legend()
plt.grid(True)
plt.show()


# plot distribution of score given observation did not reoffense
neg_out = df1[df1['outcome'] == 0]
plt.figure(figsize=(8, 5))

for attr in attributes:
    sub_attr = neg_out[neg_out['attribute'] == attr]
    y = sc.get_freq(sub_attr)
    plt.plot(scores, y, marker='o', label=f"{race_map[attr]}")

plt.title("Score Distribution Given No Reoffense (Y=0)")
plt.xlabel("Score")
plt.ylabel("Probability")
plt.xticks(scores)
plt.legend()
plt.grid(True)
plt.show()
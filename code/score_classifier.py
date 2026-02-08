import numpy as np
import scipy as sp
import pandas as pd
from scipy.optimize import linprog
import sympy as sp


def emp_prob(t: float, R: list) -> float:
    '''
    Compute the empirical probability of positive outcome of the indicator
    1_{R>t} as a function of t.

    R: list of score.
    t: whatever threshold we want to use.
    '''
    p = 0
    n = len(R)
    for r in R:
        p += int(r > t)
    return p / n


def roc_curve(X: pd.DataFrame,
              A=None) -> np.ndarray:
    '''
    Get the ROC curve (FP, TP) conditioned on attribute A. 
    If score is continuous interpolate linearly in between data point
    Else output all attainable TP and FP rates.

    X: data matrix
    A: attribute to condition upon
    '''
    # recover correct grouping of data and extract observed score.
    if A is None:
        df = X
    else:
        df = X[X["attribute"] == A]

    # condition score on outcome
    df_1 = df[df["outcome"] == 1]
    df_0 = df[df["outcome"] == 0]
    R_1 = df_1["score"]
    R_0 = df_0['score']

    # compute empirical FP and TP rate
    roc_curve = np.round(np.array([(emp_prob(t, R_0), emp_prob(t, R_1), t) for t in range(0, 11)]), 4)
    gamma_map = {}
    for fp, tp, t in roc_curve:
        if (fp, tp) not in gamma_map:
            gamma_map[(fp, tp)] = t
    # roc_curve = np.array([(fp, tp, gamma_map[(fp, tp)]) for fp, tp in gamma_map])
    return roc_curve, gamma_map


def get_target_eq_opp(gamma_hats: np.ndarray,
                      alpha: float,
                      beta: float,
                      neg_prob: list,
                      which_opp: int) -> np.array:
    '''
    Given some false positive cost alpha, and false negative cost beta, find the optimal
    true postive rate attainable by all conditional ROC curve.
    '''
    Z = which_opp

    n_hull = len(gamma_hats)

    # defined number of threshold to consider.
    m = 11

    # number of parameters for the emprical rates
    num_lam = m * n_hull

    A_eq = np.zeros((2 * n_hull, num_lam + 1))
    b_eq = np.zeros(2 * n_hull)
    c = np.zeros(num_lam + 1)
    c[-1] = -beta

    # Enforce intersection and simplex constraints
    # generate coefficient matrix.
    for i, gamma in enumerate(gamma_hats):
        row_x = np.zeros(num_lam + 1)
        row_simp = np.zeros(num_lam + 1)

        row_x[m * i: m * (i + 1)] = gamma[:, Z]
        row_simp[m * i: m * (i + 1)] = np.ones(m)
        c[m*i: m*(i + 1)] = alpha * neg_prob[i] * gamma[:, 1 - Z]

        row_x[-1] = -1
        A_eq[2*i] = row_x
        A_eq[2*i + 1] = row_simp
        b_eq[2*i + 1] = 1

    # Bounds
    bounds = [(0, 1)] * (num_lam + 1)

    res = linprog(c, A_eq=np.array(A_eq), b_eq=np.array(b_eq), bounds=bounds)

    if not res.success:
        raise ValueError("LP infeasible (intersection empty).")

    x_opt = res.x[-1]

    return np.array(x_opt)


def get_target_eq_odd(gamma_hats: np.ndarray,
                      alpha: float,
                      beta: float) -> np.array:
    '''
    Compute the optimal TP and FP rates lying in the intersection of the ROC convex hull

    gamma_hats: list of roc curve as given by roc_curve function.
    alpha: cost of a false positive
    beta: cost of false negative

    Function specifically works for COMPAS data.
    '''
    n_hull = len(gamma_hats)

    # get the number of parameters per hull i.e. number of
    # attainable TP and FP rates.
    m = 11
    num_lam = m * n_hull

    A_eq = np.zeros((3 * n_hull, num_lam + 2))
    b_eq = np.zeros(3 * n_hull)

    # Enforce intersection and simplex constraints
    # generate coefficient matrix.
    for i, gamma in enumerate(gamma_hats):
        row_x = np.zeros(num_lam + 2)
        row_y = np.zeros(num_lam + 2)
        row_simp = np.zeros(num_lam + 2)

        row_x[m * i: m * (i + 1)] = gamma[:, 0]
        row_y[m * i: m * (i + 1)] = gamma[:, 1]
        row_simp[m * i: m * (i + 1)] = np.ones(m)

        row_x[-2] = -1
        row_y[-1] = -1
        A_eq[3*i] = row_x
        A_eq[3*i+1] = row_y
        A_eq[3*i+2] = row_simp
        b_eq[3*i + 2] = 1

    # Bounds
    bounds = [(0, 1)] * (num_lam) + [(0, 1), (0, 1)]

    # Objective
    c = np.zeros(num_lam + 2)
    c[-2] = alpha
    c[-1] = -beta

    res = linprog(c, A_eq=np.array(A_eq), b_eq=np.array(b_eq), bounds=bounds)

    if not res.success:
        raise ValueError("LP infeasible (intersection empty).")

    x_opt = res.x[-2]
    y_opt = res.x[-1]

    return np.array([x_opt, y_opt])


# convex pair function
def convex_pair(gamma_1, gamma_2, pi):
    return pi*gamma_1 + (1 - pi)*gamma_2


def convex_triplet(gamma_1, gamma_2, gamma_3, pi_1, pi_2):
    return pi_1*gamma_1 + (1 - pi_1)*(pi_2*gamma_2 + (1 - pi_2)*gamma_3)


def get_all_pairs(array: np.ndarray) -> np.ndarray:
    '''
    Given an array with shape (m, 2) return all the possible pairs
    Output has shape (num_pair, 2, 2).
    '''
    m = len(array)
    num_pair = m * (m - 1) // 2
    all_pair = np.zeros((num_pair, 2, 2))
    row = 0
    for i in range(m - 1):
        for j in range(i + 1, len(array)):
            all_pair[row, 0] = array[i]
            all_pair[row, 1] = array[j]
            row += 1
    return all_pair


def get_all_triplets(array: np.ndarray):
    '''
    Given an array with shape (m, 2) return all the possible pairs
    Output has shape (num_triplet, 3, 2).
    '''
    m = len(array)
    num_triplets = m * (m - 1) * (m - 2) // 6

    all_triplets = np.zeros((num_triplets, 3, 2))

    row = 0
    for i in range(m - 2):
        for j in range(i + 1, m - 1):
            for k in range(j + 1, m):
                all_triplets[row, 0] = array[i]
                all_triplets[row, 1] = array[j]
                all_triplets[row, 2] = array[k]
                row += 1

    return all_triplets


def get_single_threshold(roc_curve, gamma_star):
    '''
    Given a ROC curve and target FP and TP rates recover the 
    fixed threshold attaining it if it exists.
    '''
    emp_gamma = roc_curve[:, :2]
    single_tau = []
    i = np.where(np.all(np.isclose(emp_gamma, gamma_star, atol=1e-8), axis=1))[0]
    if len(i) > 0:
        single_tau.append(roc_curve[i[0]])
    if single_tau:
        return single_tau
    else:
        return np.nan


def get_double_threshold(roc_curve, gamma_star, gamma_map):
    '''
    Given the target TP and FP rates gamma_star, find a convex combination 
    of the TP and FP rates on the roc curve acheiving said rate.

    Input:
    - gamma_star: np.array with shape (2)
    - roc_curve: np.array with shape (n, 3)
    - gamma_map: dictionnary mapping TP and FP rates to their
    threshold on the ROC curve.
    '''
    min_pi = 0.001
    emp_gamma = roc_curve[:, :2]
    gamma_pair = get_all_pairs(emp_gamma)
    double_tau = []
    for pair in gamma_pair:
        A = (pair[0] - pair[1]).reshape(2,1)
        b = gamma_star - pair[1]
        
        # solve least squares
        pi1, residuals, rank, s = np.linalg.lstsq(A, b, rcond=None)
        pi1 = pi1[0]
        pi2 = 1 - pi1
        
        # check if solution exists and is a convex combination
        res = residuals[0] if residuals.size > 0 else 0
        if np.isclose(res, 0, atol=1e-8) and 0 <= pi1 <= 1 and pi1 >= min_pi and pi2 >= min_pi:
            arr_1 = [pair[0][0], pair[0][1], gamma_map[tuple(pair[0])], pi1]
            arr_2 = [pair[1][0], pair[1][1], gamma_map[tuple(pair[1])], pi2]
            double_tau.append(np.array([arr_1, arr_2]))
    return double_tau


    # for i, pair in enumerate(gamma_pair):

    #     # solve system of equation
    #     # pi*TP_1 + (1-pi)TP_2 = TP_*
    #     # pi*FP_1 + (1-pi)FP_2 = FP_*
    #     # for all possible pairs.
    #     pi_1 = (gamma_star[0] - pair[1, 0]) / (pair[0, 0] - pair[1, 0])
    #     pi_2 = (gamma_star[1] - pair[1, 1]) / (pair[0, 1] - pair[1, 1])
    #     if np.isclose(pi_1, pi_2, atol=1e-8) and 0 < pi_1 < 1:
    #         arr_1 = ([pair[0][0], pair[0][1], gamma_map[tuple(pair[0])], pi_1])
    #         arr_2 = ([pair[1][0], pair[1][1], gamma_map[tuple(pair[1])], 1 - pi_1])
    #         double_tau.append(np.array([arr_1, arr_2]))

    return double_tau


def get_triple_threshold(roc_curve, gamma_star, gamma_map):
    '''
    Given ROC curve, recover all the predictors satifying equalized odd 
    based on the randomization of three threshold
    '''
    min_pi = 0.0001
    emp_gamma = roc_curve[:, :2]
    gamma_triplet = get_all_triplets(emp_gamma)
    triple_tau = []
    for i, triplet in enumerate(gamma_triplet):
        A = np.vstack([triplet.T, np.ones(3)])
        rhs = np.array([gamma_star[0], gamma_star[1], 1.0])
        pi = np.linalg.solve(A, rhs)

        if np.all(pi >= -1e-8) and np.all(pi <= 1 + 1e-8):
            pi = np.clip(pi, 0, 1)
            arrs = []
            if np.all(pi >= min_pi):
                for j in range(3):
                    tp, fp = round(triplet[j,0],4), round(triplet[j,1],4)
                    tau = gamma_map[(tp, fp)]
                    arrs.append([triplet[j,0], triplet[j,1], tau, pi[j]])
                triple_tau.append(np.array(arrs))
    return triple_tau


def min_randomness(threshold: np.ndarray,
                   is_tuple: bool,
                   A: int,
                   df: pd.DataFrame):
    '''
    Given a list of threshold, pick whichever minimizes the number of 
    people with scores lying in between.
    '''
    num_rand = []
    df = df[df['attribute'] == A]
    for pred in threshold:
        
        # if predictor uses two threshold, we minimize the number of obs in that interval.
        if is_tuple:
            taus = [pred[0, 2], pred[1, 2]]
        else:
            taus = [pred[0, 2], pred[1, 2], pred[2, 2]]

        tau_min = min(taus)
        tau_plus = max(taus)
        num_obs = len(df[(df["score"] > tau_min) & (df["score"] <= tau_plus)])
        print(num_obs)
        num_rand.append(num_obs)

    # keep predictors with the minimum possible count.
    min_count = min(num_rand)
    print(min_count)
    threshold_ref = [threshold[i] for i, val in enumerate(num_rand) if val == min_count]
    return threshold_ref


def min_tau_dist(threshold: np.ndarray,
                 is_tuple: bool,
                 A: int,
                 df: pd.DataFrame):
    '''
    Given a list of threshold pick whichever minimizes the the distance
    between the smallest and the biggest threshold.
    '''
    tau_dist = []
    df = df[df['attribute'] == A]
    for pred in threshold:
        
        # if predictor uses two threshold, we minimize the number of obs in that interval.
        if is_tuple:
            taus = [pred[0][2], pred[1][2]]
        else:
            taus = [pred[0][2], pred[1][2], pred[2][2]]

        tau_min = min(taus)
        tau_plus = max(taus)

        tau_dist.append(tau_plus - tau_min)

    # keep predictors with the minimum possible count.
    min_dist = min(tau_dist)
    print(min_dist)
    threshold_ref = [threshold[i] for i, val in enumerate(tau_dist) if val == min_dist]
    return threshold_ref


def target_in_tau(threshold: np.ndarray,
                  is_tuple: bool,
                  A: int,
                  df: pd.DataFrame,
                  tau_target: int):
    '''
    For some target threshold, retain only the threshold that contains it
    '''
    tau_in = []
    df = df[df['attribute'] == A]
    for pred in threshold:
        
        # if predictor uses two threshold, we minimize the number of obs in that interval.
        if is_tuple:
            taus = [pred[0][2], pred[1][3]]
        else:
            taus = [pred[0][2], pred[1][2], pred[2][2]]

        tau_min = int(min(taus))
        tau_plus = int(max(taus))

        if tau_target >= tau_min and tau_target <= tau_plus:
            tau_in.append(1)
        else:
            tau_in.append(1)

    # keep predictors with the minimum possible count.
    threshold_ref = [threshold[i] for i, val in enumerate(tau_in) if val == 1]
    return threshold_ref


def get_freq(sub):
    scores = np.arange(1, 11)
    counts = np.array([(sub['score'] == s).sum() for s in scores])
    total = counts.sum()
    return counts / total if total > 0 else counts 


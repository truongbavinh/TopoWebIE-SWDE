
def prf1(tp, fp, fn):
    P = tp/(tp+fp) if (tp+fp)>0 else 0.0
    R = tp/(tp+fn) if (tp+fn)>0 else 0.0
    F1 = (2*P*R/(P+R)) if (P+R)>0 else 0.0
    return P, R, F1

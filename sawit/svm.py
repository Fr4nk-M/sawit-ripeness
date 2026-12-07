"""SVC dengan batas iterasi solver.

Kernel linear dengan C besar (10, 100) sangat lambat pada data yang tidak terpisah sempurna
(libsvm tidak konvergen). Batas iterasi menjaga grid pencarian Tabel 3.4 proposal tetap
dapat dijalankan dalam waktu wajar; konfigurasi demikian praktis tidak akan terpilih karena
skor cross-validation-nya tidak lebih baik daripada C kecil.
"""
import warnings

from sklearn.exceptions import ConvergenceWarning
from sklearn.svm import SVC

MAX_ITER = 200_000


class BoundedSVC(SVC):
    def __init__(self, *, C=1.0, kernel="rbf", gamma="scale", class_weight=None,
                 cache_size=500, random_state=None, max_iter=MAX_ITER):
        super().__init__(C=C, kernel=kernel, gamma=gamma, class_weight=class_weight,
                         cache_size=cache_size, random_state=random_state, max_iter=max_iter)

    def fit(self, X, y, sample_weight=None):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            return super().fit(X, y, sample_weight)

"""ByteTrack (Zhang va cs. 2022) bang numpy/scipy, bam sat ma goc yolox/tracker/byte_tracker.py, chay tren CPU.
Dung: tr = ByteTracker(frame_rate=25); ids, tlwhs = tr.update(dets)   # dets: mang (n, 5) = x, y, w, h, score; goi theo tung khung
Vao: detection moi khung (toa do anh, tlwh); Ra: (id, tlwh) cua cac track dang hoat dong. Trang thai nam trong doi tuong, khong co bien toan cuc.

Khac ma goc (co chu y): (1) bo dem ID nam trong tung doi tuong tracker de sao chep trang thai (copy.deepcopy) tai diem chuyen
detector khong anh huong nhau; (2) linear_assignment dung scipy voi ma tran mo rong giong lap.lapjv(extend_cost, cost_limit);
(3) khong loc ket qua theo ti le khung hay dien tich (ma goc chi loc luc ghi file danh gia). Quy uoc IoU +1 pixel nhu cython_bbox.
"""
import copy

import numpy as np
import scipy.linalg
from scipy.optimize import linear_sum_assignment

NEW, TRACKED, LOST, REMOVED = 0, 1, 2, 3


class KalmanFilter:
    """Bo loc Kalman van toc hang (DeepSORT/ByteTrack): trang thai (x, y, a, h, vx, vy, va, vh), a = rong / cao."""

    def __init__(self):
        ndim, dt = 4, 1.0
        self._motion_mat = np.eye(2 * ndim, 2 * ndim)
        for i in range(ndim):
            self._motion_mat[i, ndim + i] = dt
        self._update_mat = np.eye(ndim, 2 * ndim)
        self._wp = 1.0 / 20
        self._wv = 1.0 / 160

    def initiate(self, measurement):
        mean = np.r_[measurement, np.zeros_like(measurement)]
        h = measurement[3]
        std = [2 * self._wp * h, 2 * self._wp * h, 1e-2, 2 * self._wp * h,
               10 * self._wv * h, 10 * self._wv * h, 1e-5, 10 * self._wv * h]
        return mean, np.diag(np.square(std))

    def predict(self, mean, covariance):
        h = mean[3]
        std = [self._wp * h, self._wp * h, 1e-2, self._wp * h, self._wv * h, self._wv * h, 1e-5, self._wv * h]
        motion_cov = np.diag(np.square(std))
        mean = self._motion_mat @ mean
        covariance = self._motion_mat @ covariance @ self._motion_mat.T + motion_cov
        return mean, covariance

    def project(self, mean, covariance):
        h = mean[3]
        std = [self._wp * h, self._wp * h, 1e-1, self._wp * h]
        innovation_cov = np.diag(np.square(std))
        mean = self._update_mat @ mean
        covariance = self._update_mat @ covariance @ self._update_mat.T
        return mean, covariance + innovation_cov

    def update(self, mean, covariance, measurement):
        projected_mean, projected_cov = self.project(mean, covariance)
        chol, lower = scipy.linalg.cho_factor(projected_cov, lower=True, check_finite=False)
        gain = scipy.linalg.cho_solve((chol, lower), (covariance @ self._update_mat.T).T, check_finite=False).T
        innovation = measurement - projected_mean
        new_mean = mean + innovation @ gain.T
        new_cov = covariance - gain @ projected_cov @ gain.T
        return new_mean, new_cov


def tlwh_to_xyah(tlwh):
    ret = np.asarray(tlwh, dtype=np.float64).copy()
    ret[:2] += ret[2:] / 2
    ret[2] /= ret[3]
    return ret


def tlwh_to_tlbr(tlwh):
    ret = np.asarray(tlwh, dtype=np.float64).copy()
    ret[2:] += ret[:2]
    return ret


class STrack:
    def __init__(self, tlwh, score):
        self._tlwh = np.asarray(tlwh, dtype=np.float64)
        self.kalman_filter = None
        self.mean, self.covariance = None, None
        self.is_activated = False
        self.score = score
        self.tracklet_len = 0
        self.state = NEW
        self.track_id = 0
        self.frame_id = 0
        self.start_frame = 0

    @property
    def end_frame(self):
        return self.frame_id

    @property
    def tlwh(self):
        if self.mean is None:
            return self._tlwh.copy()
        ret = self.mean[:4].copy()
        ret[2] *= ret[3]
        ret[:2] -= ret[2:] / 2
        return ret

    @property
    def tlbr(self):
        return tlwh_to_tlbr(self.tlwh)

    def predict(self):
        mean_state = self.mean.copy()
        if self.state != TRACKED:
            mean_state[7] = 0
        self.mean, self.covariance = self.kalman_filter.predict(mean_state, self.covariance)

    def activate(self, kalman_filter, frame_id, track_id):
        self.kalman_filter = kalman_filter
        self.track_id = track_id
        self.mean, self.covariance = kalman_filter.initiate(tlwh_to_xyah(self._tlwh))
        self.tracklet_len = 0
        self.state = TRACKED
        if frame_id == 1:
            self.is_activated = True
        self.frame_id = frame_id
        self.start_frame = frame_id

    def re_activate(self, new_track, frame_id):
        self.mean, self.covariance = self.kalman_filter.update(self.mean, self.covariance, tlwh_to_xyah(new_track.tlwh))
        self.tracklet_len = 0
        self.state = TRACKED
        self.is_activated = True
        self.frame_id = frame_id
        self.score = new_track.score

    def update(self, new_track, frame_id):
        self.frame_id = frame_id
        self.tracklet_len += 1
        self.mean, self.covariance = self.kalman_filter.update(self.mean, self.covariance, tlwh_to_xyah(new_track.tlwh))
        self.state = TRACKED
        self.is_activated = True
        self.score = new_track.score

    def mark_lost(self):
        self.state = LOST

    def mark_removed(self):
        self.state = REMOVED


def bbox_ious(atlbrs, btlbrs):
    """IoU theo quy uoc +1 pixel (cython_bbox cua ma goc)."""
    a = np.asarray(atlbrs, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(btlbrs, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    iw = np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]) + 1
    ih = np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]) + 1
    inter = np.clip(iw, 0, None) * np.clip(ih, 0, None)
    area_a = (a[:, 2] - a[:, 0] + 1) * (a[:, 3] - a[:, 1] + 1)
    area_b = (b[:, 2] - b[:, 0] + 1) * (b[:, 3] - b[:, 1] + 1)
    return inter / (area_a[:, None] + area_b[None, :] - inter)


def iou_distance(atracks, btracks):
    atlbrs = [t.tlbr for t in atracks]
    btlbrs = [t.tlbr for t in btracks]
    return 1 - bbox_ious(atlbrs, btlbrs)


def fuse_score(cost_matrix, detections):
    if cost_matrix.size == 0:
        return cost_matrix
    iou_sim = 1 - cost_matrix
    det_scores = np.array([d.score for d in detections])[None, :].repeat(cost_matrix.shape[0], axis=0)
    return 1 - iou_sim * det_scores


def linear_assignment(cost_matrix, thresh):
    """Giong lap.lapjv(extend_cost=True, cost_limit=thresh): cap co chi phi > thresh khong bao gio duoc chon.
    Tra ve (matches [(i, j)], hang chua ghep, cot chua ghep)."""
    n, m = cost_matrix.shape
    if n == 0 or m == 0:
        return np.empty((0, 2), dtype=int), list(range(n)), list(range(m))
    ext = np.full((n + m, n + m), thresh / 2.0)
    ext[n:, m:] = 0.0
    ext[:n, :m] = cost_matrix
    rows, cols = linear_sum_assignment(ext)
    matches, ua, ub = [], [], []
    col_of = {int(r): int(c) for r, c in zip(rows, cols)}
    matched_cols = set()
    for i in range(n):
        j = col_of[i]
        if j < m:
            matches.append((i, j))
            matched_cols.add(j)
        else:
            ua.append(i)
    ub = [j for j in range(m) if j not in matched_cols]
    return np.asarray(matches, dtype=int).reshape(-1, 2), ua, ub


def joint_stracks(a, b):
    exists, res = {}, []
    for t in a:
        exists[t.track_id] = 1
        res.append(t)
    for t in b:
        if not exists.get(t.track_id, 0):
            exists[t.track_id] = 1
            res.append(t)
    return res


def sub_stracks(a, b):
    stracks = {t.track_id: t for t in a}
    for t in b:
        stracks.pop(t.track_id, None)
    return list(stracks.values())


def remove_duplicate_stracks(a, b):
    pdist = iou_distance(a, b)
    pairs = np.where(pdist < 0.15)
    dupa, dupb = [], []
    for p, q in zip(*pairs):
        timep = a[p].frame_id - a[p].start_frame
        timeq = b[q].frame_id - b[q].start_frame
        if timep > timeq:
            dupb.append(q)
        else:
            dupa.append(p)
    return [t for i, t in enumerate(a) if i not in dupa], [t for i, t in enumerate(b) if i not in dupb]


class ByteTracker:
    """Tham so mac dinh cua ma goc: track_thresh 0.6, match_thresh 0.8, track_buffer 30 (tinh theo fps/30), nguong thap 0.1."""

    def __init__(self, frame_rate=30.0, track_thresh=0.6, match_thresh=0.8, track_buffer=30, low_thresh=0.1):
        self.tracked_stracks, self.lost_stracks, self.removed_stracks = [], [], []
        self.frame_id = 0
        self.track_thresh = track_thresh
        self.match_thresh = match_thresh
        self.low_thresh = low_thresh
        self.det_thresh = track_thresh + 0.1
        self.buffer_size = int(frame_rate / 30.0 * track_buffer)
        self.max_time_lost = self.buffer_size
        self.kalman_filter = KalmanFilter()
        self.next_id = 1

    def _multi_predict(self, stracks):
        for st in stracks:
            st.predict()

    def update(self, dets):
        """dets: (n, 5) = x, y, w, h, score (tlwh). Tra ve (ids, tlwhs) cua cac track dang hoat dong sau khi cap nhat."""
        self.frame_id += 1
        activated, refind, lost, removed = [], [], [], []
        dets = np.asarray(dets, dtype=np.float64).reshape(-1, 5)
        scores = dets[:, 4]
        tlwhs = dets[:, :4]
        remain = scores > self.track_thresh
        second = np.logical_and(scores > self.low_thresh, scores < self.track_thresh)
        detections = [STrack(t, s) for t, s in zip(tlwhs[remain], scores[remain])]
        detections_second = [STrack(t, s) for t, s in zip(tlwhs[second], scores[second])]

        unconfirmed, tracked = [], []
        for t in self.tracked_stracks:
            (tracked if t.is_activated else unconfirmed).append(t)

        pool = joint_stracks(tracked, self.lost_stracks)
        self._multi_predict(pool)
        dists = fuse_score(iou_distance(pool, detections), detections)
        matches, u_track, u_det = linear_assignment(dists, self.match_thresh)
        for it, idt in matches:
            track, det = pool[it], detections[idt]
            if track.state == TRACKED:
                track.update(det, self.frame_id)
                activated.append(track)
            else:
                track.re_activate(det, self.frame_id)
                refind.append(track)

        r_tracked = [pool[i] for i in u_track if pool[i].state == TRACKED]
        dists = iou_distance(r_tracked, detections_second)
        matches, u_track2, _ = linear_assignment(dists, 0.5)
        for it, idt in matches:
            track, det = r_tracked[it], detections_second[idt]
            if track.state == TRACKED:
                track.update(det, self.frame_id)
                activated.append(track)
            else:
                track.re_activate(det, self.frame_id)
                refind.append(track)
        for it in u_track2:
            track = r_tracked[it]
            if track.state != LOST:
                track.mark_lost()
                lost.append(track)

        detections = [detections[i] for i in u_det]
        dists = fuse_score(iou_distance(unconfirmed, detections), detections)
        matches, u_unconf, u_det = linear_assignment(dists, 0.7)
        for it, idt in matches:
            unconfirmed[it].update(detections[idt], self.frame_id)
            activated.append(unconfirmed[it])
        for it in u_unconf:
            track = unconfirmed[it]
            track.mark_removed()
            removed.append(track)

        for inew in u_det:
            track = detections[inew]
            if track.score < self.det_thresh:
                continue
            track.activate(self.kalman_filter, self.frame_id, self.next_id)
            self.next_id += 1
            activated.append(track)

        for track in self.lost_stracks:
            if self.frame_id - track.end_frame > self.max_time_lost:
                track.mark_removed()
                removed.append(track)

        self.tracked_stracks = [t for t in self.tracked_stracks if t.state == TRACKED]
        self.tracked_stracks = joint_stracks(self.tracked_stracks, activated)
        self.tracked_stracks = joint_stracks(self.tracked_stracks, refind)
        self.lost_stracks = sub_stracks(self.lost_stracks, self.tracked_stracks)
        self.lost_stracks.extend(lost)
        self.lost_stracks = sub_stracks(self.lost_stracks, self.removed_stracks)
        self.removed_stracks.extend(removed)
        self.tracked_stracks, self.lost_stracks = remove_duplicate_stracks(self.tracked_stracks, self.lost_stracks)

        out = [t for t in self.tracked_stracks if t.is_activated]
        ids = np.array([t.track_id for t in out], dtype=int)
        boxes = np.array([t.tlwh for t in out], dtype=np.float64).reshape(-1, 4)
        return ids, boxes

    def snapshot(self):
        """Ban sao doc lap cua toan bo trang thai (dung tai diem chuyen detector)."""
        return copy.deepcopy(self)

"""Shared geometry from Experiment 3 (unchanged feature, objects, match)."""
import numpy as np
import cv2
from scipy.optimize import linear_sum_assignment
FEATURES = ('area_px2', 'perimeter_px', 'equivalent_diameter_px', 'major_axis_px', 'minor_axis_px', 'axis_ratio', 'circularity', 'eccentricity', 'solidity')


def feature(mask):
    y, x = np.nonzero(mask)
    a = len(x)
    if a == 0:
        raise ValueError('Empty instance')
    # Unit-square pixel geometry: exact area and exposed horizontal/vertical edges.
    h_edges = np.count_nonzero(mask[:, 1:] & mask[:, :-1])
    v_edges = np.count_nonzero(mask[1:, :] & mask[:-1, :])
    p = 4*a - 2*(h_edges + v_edges)
    xy = np.column_stack((x, y)).astype(np.float64)
    centered = xy - xy.mean(axis=0)
    eig = np.linalg.eigvalsh(centered.T @ centered / a + np.eye(2)/12)
    minor, major = 4*np.sqrt(eig)
    # Convex hull of the union of unit pixel squares (not pixel centers).
    hull = cv2.convexHull(xy.astype(np.float32)).reshape(-1, 2)
    corners = (hull[:, None, :] + np.array([[0,0],[0,1],[1,0],[1,1]], dtype=np.float32)).reshape(-1,2)
    convex_area = cv2.contourArea(cv2.convexHull(corners))
    return dict(zip(FEATURES, map(float, (a, p, 2*np.sqrt(a/np.pi), major, minor, major/minor, 4*np.pi*a/p**2, np.sqrt(max(0., 1-(minor/major)**2)), a/convex_area))))


def objects(masks, shape):
    union = np.zeros(shape, dtype=bool)
    items = []
    for m in masks:
        m = np.asarray(m, dtype=bool)
        if m.shape != shape or not m.any():
            raise ValueError('Invalid instance shape or empty mask')
        yy, xx = np.nonzero(m)
        y0, y1, x0, x1 = yy.min(), yy.max()+1, xx.min(), xx.max()+1
        crop = m[y0:y1, x0:x1].copy()
        items.append(((y0,y1,x0,x1), crop, feature(crop)))
        union |= m
    return items, union


def match(gt, pred, threshold=.5):
    # Maximize count of eligible pairs first, then total IoU; no double matches.
    if not gt or not pred:
        return []
    iou = np.zeros((len(gt),len(pred)), dtype=float)
    pb = np.array([p[0] for p in pred])
    for i, (box, a, af) in enumerate(gt):
        y0,y1,x0,x1 = box
        candidates = np.flatnonzero((pb[:,0]<y1)&(pb[:,1]>y0)&(pb[:,2]<x1)&(pb[:,3]>x0))
        for j in candidates:
            (z0,z1,w0,w1), b, bf = pred[j]
            l,r,t,u = max(x0,w0),min(x1,w1),max(y0,z0),min(y1,z1)
            inter = np.count_nonzero(a[t-y0:u-y0,l-x0:r-x0] & b[t-z0:u-z0,l-w0:r-w0])
            iou[i,j] = inter/(af['area_px2']+bf['area_px2']-inter)
    valid = iou >= threshold
    reward = np.where(valid, min(iou.shape)+1+iou, 0.)
    rows, cols = linear_sum_assignment(reward, maximize=True)
    return [(int(i),int(j),float(iou[i,j])) for i,j in zip(rows,cols) if valid[i,j]]



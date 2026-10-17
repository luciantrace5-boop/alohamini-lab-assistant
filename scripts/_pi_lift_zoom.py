#!/usr/bin/env python3
import cv2

im = cv2.imread("/tmp/approach_from_here/lift_lock.jpg")
cv2.imwrite("/tmp/approach_from_here/lift_lock_zoom.jpg", im[220:420, 140:420])

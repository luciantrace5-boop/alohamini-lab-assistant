#!/usr/bin/env python3
import cv2

w = cv2.imread("/tmp/approach_from_here/wrist_lock.jpg")
cv2.imwrite("/tmp/approach_from_here/wrist_lock_zoom.jpg", w[160:340, 140:380])
im = cv2.imread("/tmp/approach_from_here/lift_lock.jpg")
cv2.imwrite("/tmp/approach_from_here/lift_lock_zoom.jpg", im[250:400, 150:360])

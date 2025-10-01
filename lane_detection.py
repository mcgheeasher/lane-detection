import cv2
import numpy as np

DEBUG = True

def canny(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    return edges

def region_of_interest(edges):
    height, width = edges.shape
    mask = np.zeros_like(edges)
    polygon = np.array([[
        (0, height),
        (width, height),
        (width, int(height * 0.6)),
        (0, int(height * 0.6))
    ]], np.int32)
    cv2.fillPoly(mask, polygon, 255)
    return cv2.bitwise_and(edges, mask)

def display_lines(frame, lines):
    line_image = np.zeros_like(frame)
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line.reshape(4)
            cv2.line(line_image, (x1, y1), (x2, y2), (0, 255, 0), 5)
    return cv2.addWeighted(frame, 0.8, line_image, 1, 1)

def main():
    cap = cv2.VideoCapture("videos/test_video.mp4")
    if not cap.isOpened():
        print("Error: Could not open video file.")
        return

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        edges = canny(frame)
        roi = region_of_interest(edges)

        if DEBUG:
            cv2.imshow("Edges", edges)
            cv2.imshow("ROI", roi)

        lines = cv2.HoughLinesP(
            roi, 2, np.pi / 180, 100, minLineLength=40, maxLineGap=5
        )
        line_image = display_lines(frame, lines)
        cv2.imshow("Lane Detection", line_image)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

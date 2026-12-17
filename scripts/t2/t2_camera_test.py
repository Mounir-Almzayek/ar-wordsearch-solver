import cv2 as cv


def main() -> None:
    """Test live video capture for T2."""
    cap = cv.VideoCapture(3, cv.CAP_V4L2)

    try:
        if not cap.isOpened():
            raise RuntimeError("Cannot open DroidCam camera")

        print("Camera connected successfully")

        while True:
            ret, frame = cap.read()

            if not ret:
                print("Failed to receive frame")
                break

            cv.imshow("T2 - Live Camera", frame)

            if cv.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cap.release()
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()

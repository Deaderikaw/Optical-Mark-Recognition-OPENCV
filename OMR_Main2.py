import cv2
import numpy as np
import utlis
import traceback
import os

webCamFeed = False
pathImage = "foto3.jpg"

# Ganti angka 1 sesuai index kamera iPhone/webcam Anda
cap = cv2.VideoCapture(1)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_BRIGHTNESS, 150)

widthImg = 600
heightImg = 800

questions = 5
choices = 5

ans = [1, 2, 0, 2, 4]

count = 0

os.makedirs("Scanned", exist_ok=True)

cv2.namedWindow("Final Result", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Final Result", 450, 650)

cv2.namedWindow("Result", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Result", 1200, 700)


while True:

    if webCamFeed:
        success, img = cap.read()

        if not success or img is None:
            print("Kamera tidak terbaca")
            continue

    else:
        img = cv2.imread(pathImage)

        if img is None:
            print("Image tidak ditemukan")
            break

    img = cv2.resize(img, (widthImg, heightImg))
    imgFinal = img.copy()
    imgBlank = np.zeros((heightImg, widthImg, 3), np.uint8)

    imgGray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )
    imgGray = clahe.apply(imgGray)

    imgBlur = cv2.GaussianBlur(imgGray, (7, 7), 1)
    imgCanny = cv2.Canny(imgBlur, 30, 100)

    imgContours = img.copy()
    imgBigContour = img.copy()

    try:
        contours, hierarchy = cv2.findContours(
            imgCanny,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        cv2.drawContours(
            imgContours,
            contours,
            -1,
            (0, 255, 0),
            2
        )

        rectCon = utlis.rectContour(contours)

        if len(rectCon) < 2:

            cv2.putText(
                imgContours,
                "OMR Sheet Not Detected",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

            imageArray = (
                [img, imgGray, imgCanny, imgContours],
                [imgBlank, imgBlank, imgBlank, imgBlank]
            )

            labels = [
                ["Original", "Gray", "Edges", "Contours"],
                ["Blank", "Blank", "Blank", "Blank"]
            ]

            stackedImage = utlis.stackImages(
                imageArray,
                0.3,
                labels
            )

            cv2.imshow("Result", stackedImage)

            key = cv2.waitKey(1)

            if key & 0xFF == ord('q'):
                break

            continue

        biggestPoints = utlis.getCornerPoints(rectCon[0])
        gradePoints = utlis.getCornerPoints(rectCon[1])

        if biggestPoints.size != 0 and gradePoints.size != 0:

            biggestPoints = utlis.reorder(biggestPoints)

            cv2.drawContours(
                imgBigContour,
                biggestPoints,
                -1,
                (0, 255, 0),
                20
            )

            pts1 = np.float32(biggestPoints)

            pts2 = np.float32([
                [0, 0],
                [widthImg, 0],
                [0, heightImg],
                [widthImg, heightImg]
            ])

            matrix = cv2.getPerspectiveTransform(pts1, pts2)

            imgWarpColored = cv2.warpPerspective(
                img,
                matrix,
                (widthImg, heightImg)
            )

            gradePoints = utlis.reorder(gradePoints)

            cv2.drawContours(
                imgBigContour,
                gradePoints,
                -1,
                (255, 0, 0),
                10
            )

            ptsG1 = np.float32(gradePoints)

            ptsG2 = np.float32([
                [0, 0],
                [325, 0],
                [0, 150],
                [325, 150]
            ])

            matrixG = cv2.getPerspectiveTransform(ptsG1, ptsG2)

            imgGradeDisplay = cv2.warpPerspective(
                img,
                matrixG,
                (325, 150)
            )

            imgWarpGray = cv2.cvtColor(
                imgWarpColored,
                cv2.COLOR_BGR2GRAY
            )

            imgThresh = cv2.adaptiveThreshold(
                imgWarpGray,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV,
                11,
                2
            )

            kernel = np.ones((3, 3), np.uint8)

            imgThresh = cv2.morphologyEx(
                imgThresh,
                cv2.MORPH_CLOSE,
                kernel
            )

            imgThresh = cv2.morphologyEx(
                imgThresh,
                cv2.MORPH_OPEN,
                kernel
            )

            boxes = utlis.splitBoxes(imgThresh)

            myPixelVal = np.zeros((questions, choices))

            countR = 0
            countC = 0

            for image in boxes:
                totalPixels = cv2.countNonZero(image)

                myPixelVal[countR][countC] = totalPixels

                countC += 1

                if countC == choices:
                    countC = 0
                    countR += 1

            myIndex = []

            for x in range(questions):
                arr = myPixelVal[x]

                maxVal = np.max(arr)
                indexVal = np.argmax(arr)

                if maxVal > 500:
                    myIndex.append(indexVal)
                else:
                    myIndex.append(-1)

            grading = []

            for x in range(questions):
                if myIndex[x] == ans[x]:
                    grading.append(1)
                else:
                    grading.append(0)

            score = (sum(grading) / questions) * 100

            print("Jawaban Terdeteksi:", myIndex)
            print("Nilai:", int(score))

            utlis.showAnswers(
                imgWarpColored,
                myIndex,
                grading,
                ans
            )

            utlis.drawGrid(imgWarpColored)

            imgRawDrawings = np.zeros_like(imgWarpColored)

            utlis.showAnswers(
                imgRawDrawings,
                myIndex,
                grading,
                ans
            )

            invMatrix = cv2.getPerspectiveTransform(pts2, pts1)

            imgInvWarp = cv2.warpPerspective(
                imgRawDrawings,
                invMatrix,
                (widthImg, heightImg)
            )

            imgRawGrade = np.zeros_like(
                imgGradeDisplay,
                np.uint8
            )

            cv2.putText(
                imgRawGrade,
                str(int(score)) + "%",
                (70, 100),
                cv2.FONT_HERSHEY_COMPLEX,
                3,
                (0, 255, 255),
                3
            )

            invMatrixG = cv2.getPerspectiveTransform(
                ptsG2,
                ptsG1
            )

            imgInvGradeDisplay = cv2.warpPerspective(
                imgRawGrade,
                invMatrixG,
                (widthImg, heightImg)
            )

            imgFinal = cv2.addWeighted(
                imgFinal,
                1,
                imgInvWarp,
                1,
                0
            )

            imgFinal = cv2.addWeighted(
                imgFinal,
                1,
                imgInvGradeDisplay,
                1,
                0
            )

            imageArray = (
                [img, imgGray, imgCanny, imgContours],
                [imgBigContour, imgThresh, imgWarpColored, imgFinal]
            )

            imgFinalDisplay = cv2.resize(
                imgFinal,
                (450, 650)
            )

            cv2.imshow("Final Result", imgFinalDisplay)

    except Exception:
        traceback.print_exc()

        imageArray = (
            [img, imgGray, imgCanny, imgContours],
            [imgBlank, imgBlank, imgBlank, imgBlank]
        )

    labels = [
        ["Original", "Gray", "Edges", "Contours"],
        ["Biggest", "Threshold", "Warp", "Final"]
    ]

    stackedImage = utlis.stackImages(
        imageArray,
        0.3,
        labels
    )

    cv2.imshow("Result", stackedImage)

    key = cv2.waitKey(1)

    if key & 0xFF == ord('s'):
        cv2.imwrite(
            f"Scanned/myImage{count}.jpg",
            imgFinal
        )

        count += 1
        print("Gambar berhasil disimpan")

    if key & 0xFF == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()
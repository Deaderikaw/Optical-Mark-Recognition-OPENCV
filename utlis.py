import cv2
import numpy as np


# ==========================================================
# STACK IMAGES
# ==========================================================
def stackImages(imgArray, scale, labels=[]):

    rows = len(imgArray)
    cols = len(imgArray[0])

    rowsAvailable = isinstance(imgArray[0], list)

    width = imgArray[0][0].shape[1]
    height = imgArray[0][0].shape[0]

    if rowsAvailable:

        for x in range(rows):
            for y in range(cols):

                imgArray[x][y] = cv2.resize(
                    imgArray[x][y],
                    (0, 0),
                    None,
                    scale,
                    scale
                )

                if len(imgArray[x][y].shape) == 2:
                    imgArray[x][y] = cv2.cvtColor(
                        imgArray[x][y],
                        cv2.COLOR_GRAY2BGR
                    )

        imageBlank = np.zeros(
            (height, width, 3),
            np.uint8
        )

        hor = [imageBlank] * rows

        for x in range(rows):
            hor[x] = np.hstack(imgArray[x])

        ver = np.vstack(hor)

    else:

        for x in range(rows):

            imgArray[x] = cv2.resize(
                imgArray[x],
                (0, 0),
                None,
                scale,
                scale
            )

            if len(imgArray[x].shape) == 2:
                imgArray[x] = cv2.cvtColor(
                    imgArray[x],
                    cv2.COLOR_GRAY2BGR
                )

        ver = np.hstack(imgArray)

    if len(labels) != 0:

        eachImgWidth = int(ver.shape[1] / cols)
        eachImgHeight = int(ver.shape[0] / rows)

        for d in range(rows):
            for c in range(cols):

                cv2.rectangle(
                    ver,
                    (c * eachImgWidth,
                     eachImgHeight * d),
                    (
                        c * eachImgWidth +
                        len(labels[d][c]) * 13 + 27,
                        30 + eachImgHeight * d
                    ),
                    (255, 255, 255),
                    cv2.FILLED
                )

                cv2.putText(
                    ver,
                    labels[d][c],
                    (
                        eachImgWidth * c + 10,
                        eachImgHeight * d + 20
                    ),
                    cv2.FONT_HERSHEY_COMPLEX,
                    0.7,
                    (255, 0, 255),
                    2
                )

    return ver


# ==========================================================
# REORDER CORNER POINTS
# ==========================================================
def reorder(myPoints):

    myPoints = myPoints.reshape((4, 2))

    myPointsNew = np.zeros(
        (4, 1, 2),
        np.int32
    )

    add = myPoints.sum(1)

    myPointsNew[0] = myPoints[np.argmin(add)]
    myPointsNew[3] = myPoints[np.argmax(add)]

    diff = np.diff(myPoints, axis=1)

    myPointsNew[1] = myPoints[np.argmin(diff)]
    myPointsNew[2] = myPoints[np.argmax(diff)]

    return myPointsNew


# ==========================================================
# FILTER RECTANGLE CONTOURS
# ==========================================================
def rectContour(contours):

    rectCon = []

    for cnt in contours:

        area = cv2.contourArea(cnt)

        # abaikan contour kecil/noise
        if area > 2000:

            peri = cv2.arcLength(cnt, True)

            approx = cv2.approxPolyDP(
                cnt,
                0.02 * peri,
                True
            )

            # hanya ambil bentuk 4 sisi
            if len(approx) == 4:
                rectCon.append({
                    "contour": cnt,
                    "area": area
                })

    # urutkan dari terbesar
    rectCon = sorted(
        rectCon,
        key=lambda x: x["area"],
        reverse=True
    )

    # ambil contour saja
    rectCon = [item["contour"] for item in rectCon]

    return rectCon


# ==========================================================
# GET CORNER POINTS
# ==========================================================
def getCornerPoints(cont):

    peri = cv2.arcLength(
        cont,
        True
    )

    approx = cv2.approxPolyDP(
        cont,
        0.02 * peri,
        True
    )

    return approx


# ==========================================================
# SPLIT OMR BOXES
# ==========================================================
def splitBoxes(img):
    rows = np.vsplit(img, 5)
    boxes = []

    for r in rows:
        cols = np.hsplit(r, 5)

        for box in cols:
            h, w = box.shape

            # Ambil area tengah bubble saja
            # supaya garis kotak dan teks tidak ikut dihitung
            crop = box[
                int(h * 0.20):int(h * 0.80),
                int(w * 0.20):int(w * 0.80)
            ]

            boxes.append(crop)

    return boxes


# ==========================================================
# DRAW GRID
# ==========================================================
def drawGrid(
        img,
        questions=5,
        choices=5):

    secW = int(img.shape[1] / choices)
    secH = int(img.shape[0] / questions)

    for i in range(questions + 1):

        cv2.line(
            img,
            (0, secH * i),
            (img.shape[1], secH * i),
            (255, 255, 0),
            2
        )

    for i in range(choices + 1):

        cv2.line(
            img,
            (secW * i, 0),
            (secW * i, img.shape[0]),
            (255, 255, 0),
            2
        )

    return img


# ==========================================================
# SHOW ANSWERS
# ==========================================================
def showAnswers(
        img,
        myIndex,
        grading,
        ans,
        questions=5,
        choices=5):

    secW = int(img.shape[1] / choices)
    secH = int(img.shape[0] / questions)

    radius = min(secW, secH) // 4

    for x in range(questions):

        if myIndex[x] == -1:
            continue

        myAns = myIndex[x]

        cX = (myAns * secW) + secW // 2
        cY = (x * secH) + secH // 2

        if grading[x] == 1:

            cv2.circle(
                img,
                (cX, cY),
                radius,
                (0, 255, 0),
                cv2.FILLED
            )

        else:

            cv2.circle(
                img,
                (cX, cY),
                radius,
                (0, 0, 255),
                cv2.FILLED
            )

            correctAns = ans[x]

            correctX = (
                correctAns * secW
            ) + secW // 2

            correctY = (
                x * secH
            ) + secH // 2

            cv2.circle(
                img,
                (correctX, correctY),
                radius // 2,
                (0, 255, 0),
                cv2.FILLED
            )

    return img
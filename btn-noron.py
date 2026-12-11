import tkinter as tk
from tkinter import *
from tkinter import ttk
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image, ImageTk
import os

try:
    model = load_model('models/mymodel.h5')
except:
    print("Không tìm thấy file model. Vui lòng kiểm tra đường dẫn!")

gesture_names = {0: 'B', 1: 'L', 2: 'F', 3: 'E', 4: 'V', 5: 'C'}

def predict_rgb_image_vgg(image):
    image = np.array(image, dtype='float32')
    image /= 255
    pred_array = model.predict(image)
    result = gesture_names[np.argmax(pred_array)]
    score = float("%0.2f" % (max(pred_array[0]) * 100))
    return result, score

def remove_background(frame):
    fgmask = bgModel.apply(frame, learningRate=learningRate)
    kernel = np.ones((3, 3), np.uint8)
    fgmask = cv2.erode(fgmask, kernel, iterations=1)
    res = cv2.bitwise_and(frame, frame, mask=fgmask)
    return res

# Cài đặt thông số logic
cap_region_x_begin = 0.5 
cap_region_y_end = 0.8
threshold = 60
blurValue = 41
bgSubThreshold = 50
learningRate = 0
predThreshold = 70
hand_size_threshold = 0.01
bgModel = None
isBgCaptured = 0

camera = cv2.VideoCapture(0)

# ============================================================
# HOÀN THIỆN GIAO DIỆN (GUI)
# ============================================================
root = tk.Tk()
root.title("HỆ THỐNG NHẬN DIỆN CỬ CHỈ")

# Tự động tính toán kích thước dựa trên màn hình người dùng
screen_width = root.winfo_screenwidth()
screen_height = root.winfo_screenheight()
app_w = int(screen_width * 0.9)
app_h = int(screen_height * 0.85)
root.geometry(f"{app_w}x{app_h}+50+50")
root.configure(background="#edfcfc")

# Cấu hình để root có thể co giãn
root.grid_columnconfigure(0, weight=1)
root.grid_rowconfigure(1, weight=1) # Phần Main Content sẽ chiếm phần lớn diện tích

# 1. HEADER SECTION
header_frame = Frame(root, bg="#edfcfc")
header_frame.grid(row=0, column=0, sticky="ew", pady=10)

# Load Logo (với xử lý lỗi nếu thiếu file)
try:
    logo_img = Image.open("haui.png").resize((70, 70), Image.LANCZOS)
    logo_photo = ImageTk.PhotoImage(logo_img)
    logo_label = Label(header_frame, image=logo_photo, bg="#edfcfc")
    logo_label.pack(side=LEFT, padx=30)
except Exception:
    pass

title_container = Frame(header_frame, bg="#edfcfc")
title_container.pack(side=LEFT, fill=X, expand=True)

Label(title_container, text="ĐẠI HỌC CÔNG NGHIỆP HÀ NỘI", font=('Helvetica', 20, 'bold'), fg='#011638', bg='#edfcfc').pack()
Label(title_container, text="TRƯỜNG ĐIỆN - ĐIỆN TỬ", font=('Helvetica', 16, 'bold'), fg='#011638', bg='#edfcfc').pack()
Label(title_container, text="THIẾT KẾ MÔ HÌNH MẠNG NƠ-RON NHẬN DIỆN CỬ CHỈ", font=('Helvetica', 14, 'italic'), fg='#011638', bg='#edfcfc').pack()

# 2. MAIN CONTENT SECTION
main_frame = Frame(root, bg="#edfcfc")
main_frame.grid(row=1, column=0, sticky="nsew", padx=20)
main_frame.grid_columnconfigure(0, weight=3) # Camera Feed chiếm 3 phần
main_frame.grid_columnconfigure(1, weight=1) # Kết quả chiếm 1 phần
main_frame.grid_rowconfigure(0, weight=1)

# Left Column: Camera Feed
left_panel = Frame(main_frame, bg="#edfcfc", bd=1, relief=SOLID)
left_panel.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)
Label(left_panel, text="CAMERA FEED (LIVE)", font=("Helvetica", 12, "bold"), bg="#edfcfc", fg="#2a9d8f").pack(pady=5)

video_label = Label(left_panel, bg="black")
video_label.pack(fill=BOTH, expand=True, padx=5, pady=5)

# Right Column: ROI & Results
right_panel = Frame(main_frame, bg="#edfcfc")
right_panel.grid(row=0, column=1, sticky="nsew", padx=10, pady=10)

# Binary Display (ROI)
Label(right_panel, text="VÙNG XỬ LÝ (ROI)", font=("Helvetica", 12, "bold"), bg="#edfcfc").pack()
th_frame = Frame(right_panel, width=224, height=224, bg="black", bd=2, relief=SUNKEN)
th_frame.pack(pady=10)
th_frame.pack_propagate(False) # Giữ khung cố định
th_label = Label(th_frame, bg="black")
th_label.pack(fill=BOTH, expand=True)

# Prediction Results Area
result_frame = Frame(right_panel, bg="#ffffff", bd=1, relief=SOLID, padx=10, pady=20)
result_frame.pack(pady=20, fill=X)

gesture_label1 = Label(result_frame, text="Cử chỉ: --", font=("Helvetica", 22, "bold"), bg="#ffffff", fg="#d90429")
gesture_label1.pack(pady=5)
gesture_label2 = Label(result_frame, text="Độ chính xác: 0%", font=("Helvetica", 14), bg="#ffffff", fg="#333333")
gesture_label2.pack(pady=5)

# 3. CONTROLS SECTION
button_frame = Frame(root, bg="#edfcfc")
button_frame.grid(row=2, column=0, pady=15)

def capture_background():
    global bgModel, isBgCaptured
    bgModel = cv2.createBackgroundSubtractorMOG2(0, bgSubThreshold)
    isBgCaptured = 1

def reset_background():
    global bgModel, isBgCaptured
    bgModel = None
    isBgCaptured = 0
    gesture_label1.config(text="Cử chỉ: --")
    gesture_label2.config(text="Độ chính xác: 0%")

btn_style = {"width": 18, "height": 1, "font": ("Helvetica", 12, "bold"), "cursor": "hand2"}
Button(button_frame, text="CHỤP NỀN", command=capture_background, bg="#2a9d8f", fg="black", **btn_style).pack(side=LEFT, padx=15)
Button(button_frame, text="XÓA NỀN", command=reset_background, bg="#cf2c03", fg="black", **btn_style).pack(side=LEFT, padx=15)

# 4. FOOTER SECTION
footer_frame = Frame(root, bg="#edfcfc")
footer_frame.grid(row=3, column=0, sticky="ew", padx=30, pady=10)

Label(footer_frame, text="GVHD: TS. Nguyễn Thị Thu", font=('Helvetica', 14, 'italic'), bg='#edfcfc').pack(side=LEFT)
Label(footer_frame, text="Thực hiện: Nhóm 9", font=('Helvetica', 14, 'italic'), bg='#edfcfc').pack(side=RIGHT)

# ============================================================
# CẬP NHẬT VIDEO LOOP (Xử lý Scale hiển thị)
# ============================================================
def update_video():
    global bgModel, isBgCaptured
    ret, frame = camera.read()
    if not ret:
        root.after(10, update_video)
        return
    
    frame = cv2.bilateralFilter(frame, 5, 50, 100)
    frame = cv2.flip(frame, 1)
    
    # ROI dimensions
    f_h, f_w, _ = frame.shape
    roi_x_start = int(cap_region_x_begin * f_w)
    roi_y_end = int(cap_region_y_end * f_h)
    
    # Draw Rectangle ROI
    cv2.rectangle(frame, (roi_x_start, 0), (f_w, roi_y_end), (255, 0, 0), 2)
    
    if isBgCaptured == 1:
        img = remove_background(frame)
        img = img[0:roi_y_end, roi_x_start:f_w]
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (blurValue, blurValue), 0)
        ret, thresh = cv2.threshold(blur, threshold, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Display small threshold image (ROI)
        thresh_small = cv2.resize(thresh, (224, 224))
        img_roi = ImageTk.PhotoImage(Image.fromarray(thresh_small))
        th_label.config(image=img_roi)
        th_label.image = img_roi
        
        # Recognition logic
        hand_pixels = np.count_nonzero(thresh)
        hand_ratio = hand_pixels / (thresh.shape[0] * thresh.shape[1])
        
        if hand_ratio > hand_size_threshold:
            target = np.stack((thresh_small,) * 3, axis=-1)
            target = target.reshape(1, 224, 224, 3)
            prediction, score = predict_rgb_image_vgg(target)
            if score >= predThreshold:
                gesture_label1.config(text=f"Cử chỉ: {prediction}")
                gesture_label2.config(text=f"Độ chính xác: {score}%")

    # Hiển thị Camera Feed chính (Tự động Resize theo khung GUI)
    # Lấy kích thước thực tế của label hiển thị để resize camera
    label_w = video_label.winfo_width()
    label_h = video_label.winfo_height()
    
    if label_w > 100 and label_h > 100:
        frame_disp = cv2.resize(frame, (label_w, label_h))
    else:
        frame_disp = cv2.resize(frame, (640, 480))

    cv2_im = cv2.cvtColor(frame_disp, cv2.COLOR_BGR2RGBA)
    pil_im = Image.fromarray(cv2_im)
    img_tk = ImageTk.PhotoImage(pil_im)
    video_label.config(image=img_tk)
    video_label.image = img_tk
    
    root.after(5, update_video)

# Khởi chạy ứng dụng
update_video()
root.mainloop()

# Giải phóng camera khi đóng app
camera.release()
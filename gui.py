import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
import cv2
import torch
import numpy as np
import threading
import time
import pyttsx3
import pandas as pd

# ====================== 配置区 ======================
# 置信度阈值
CONF_THRESHOLD = 0.2
# 显示画面最大宽度
MAX_FRAME_WIDTH = 800

# 从data.yaml提取的正确类别名（共58个）
CLASS_NAMES = [
    '限速5km/h', '限速15km/h', '限速30km/h', '限速40km/h', '限速50km/h',
    '限速60km/h', '限速70km/h', '限速80km/h',
    '禁止直行和左转', '禁止直行和右转', '禁止直行', '禁止左转', '禁止左转和右转',
    '禁止右转', '禁止超车', '禁止掉头', '禁止机动车驶入', '禁止鸣喇叭',
    '解除40km/h限速', '解除50km/h限速', '直行和右转', '直行', '左转',
    '左转和右转', '右转', '掉头', '靠右侧道路行驶', '靠左侧道路行驶',
    '环岛行驶', '向左转弯', '向右转弯', '直行和向左转弯', '直行和向右转弯',
    '向左和向右转弯', '立体交叉直行和左转弯行驶', '立体交叉直行和右转弯行驶',
    '会车先行', '会车让行', '停车让行', '减速让行', '禁止通行', '禁止驶入',
    '禁止停车', '禁止长时停车', '限制高度', '限制宽度', '限制质量',
    '限制轴重', '解除禁止超车', '注意行人', '注意儿童', '注意非机动车',
    '注意信号灯', '注意落石', '易滑', '傍山险路', '堤坝路', '村庄',
    '隧道', '渡口', '驼峰桥', '施工路段', '事故易发路段', '慢行', '注意避让'
]

# ====================== 语音初始化（修复退出报错） ======================
engine = None
def init_tts():
    global engine
    if engine is None:
        engine = pyttsx3.init()
        engine.setProperty('rate', 160)
        engine.setProperty('volume', 0.9)

# 安全播报函数
def speak(text):
    global engine, last_spoken
    if engine is not None and text.strip() and text != last_spoken:
        try:
            engine.say(text)
            engine.runAndWait()
            last_spoken = text
        except:
            pass

last_spoken = ""

# ====================== 加载模型（直接写死路径，100%生效） ======================
print("正在加载模型...")
model = torch.hub.load(
    './',
    'custom',
    path=r"D:\yolov5\runs\train\exp4\weights\best.pt",
    source='local',
    force_reload=True
)
model.conf = CONF_THRESHOLD
model.iou = 0.4     
model.amp = False   
model.mosaic = True
# 强制覆盖乱码类别名
model.names = CLASS_NAMES
print("✅ 模型加载完成！共", len(model.names), "个类别")

# ====================== 主窗口 - 科技蓝主题 ======================
root = tk.Tk()
root.title("交通标志识别系统 | 科技版")
root.geometry("1150x850")
root.configure(bg="#0a192f")

# 科技风格
style = ttk.Style()
style.theme_use('clam')
style.configure("Tech.TButton", font=("微软雅黑", 10, "bold"), background="#1d3b55", foreground="white", borderwidth=0, padding=10)
style.map("Tech.TButton", background=[("active", "#2a5275")], foreground=[("active", "white")])
style.configure("Tech.TLabelframe", background="#0a192f", foreground="#64ffda", font=("微软雅黑", 11, "bold"))
style.configure("Tech.TLabelframe.Label", background="#0a192f", foreground="#64ffda")

# ====================== 全局变量 ======================
panel = None
result_text = None
cap = None
is_camera_running = False
current_image = None

# ====================== 显示画面 ======================
def display_frame(frame):
    global panel
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w = frame_rgb.shape[:2]
    scale = min(MAX_FRAME_WIDTH / w, 1)
    new_w, new_h = int(w * scale), int(h * scale)
    frame_resized = cv2.resize(frame_rgb, (new_w, new_h))
    img = Image.fromarray(frame_resized)
    imgtk = ImageTk.PhotoImage(image=img)
    if panel is None:
        panel = tk.Label(frame_area, bg="#0a192f", relief="solid", bd=2, highlightbackground="#64ffda", highlightcolor="#64ffda")
        panel.pack(pady=12, padx=12, fill=tk.BOTH, expand=True)
    panel.config(image=imgtk)
    panel.image = imgtk

# ====================== 更新识别结果 ======================
def update_result(results):
    result_text.delete(1.0, tk.END)
    detections = results.pandas().xyxy[0]
    if len(detections) == 0:
        result_text.insert(tk.END, "未识别到交通标志\n")
        return
    res_text = ""
    for _, row in detections.iterrows():
        line = f"▶ 标志：{row['name']}   置信度：{row['confidence']:.2f}\n"
        result_text.insert(tk.END, line)
        res_text += f"{row['name']}，"
    speak(f"检测到交通标志：{res_text[:-1]}")

# ====================== 导出Excel ======================
def export_result():
    try:
        if current_image is None:
            messagebox.showwarning("提示", "请先选择图片")
            return
        res = model(current_image)
        df = res.pandas().xyxy[0]
        if len(df) == 0:
            messagebox.showinfo("提示", "暂无识别结果可导出")
            return
        path = filedialog.asksaveasfilename(defaultextension=".xlsx", filetypes=[("Excel文件", "*.xlsx")])
        if path:
            df.to_excel(path, index=False)
            messagebox.showinfo("成功", "识别结果已导出")
    except Exception as e:
        messagebox.showerror("错误", f"导出失败：{str(e)}")

# ====================== 图片识别 ======================
def open_image():
    global current_image
    path = filedialog.askopenfilename(filetypes=[("图片", "*.jpg *.jpeg *.png *.bmp")])
    if not path:
        return
    img = cv2.imread(path)
    current_image = img
    res = model(img)
    display_frame(np.squeeze(res.render()))
    update_result(res)

# ====================== 视频识别 ======================
def open_video():
    path = filedialog.askopenfilename(filetypes=[("视频", "*.mp4 *.avi *.mov *.mkv")])
    if not path:
        return
    stop_camera()
    cap = cv2.VideoCapture(path)
    while cap.isOpened():
        ret, f = cap.read()
        if not ret:
            break
        res = model(f)
        display_frame(np.squeeze(res.render()))
        update_result(res)
        root.update()
        time.sleep(0.01)
    cap.release()

# ====================== 摄像头 ======================
def switch_camera():
    global is_camera_running, cap
    if not is_camera_running:
        is_camera_running = True
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            messagebox.showerror("错误", "无法打开摄像头")
            is_camera_running = False
            return
        threading.Thread(target=camera_task, daemon=True).start()
    else:
        stop_camera()

def camera_task():
    global is_camera_running
    while is_camera_running:
        ret, f = cap.read()
        f = cv2.resize(f, (640, 640))
        f = cv2.convertScaleAbs(f, alpha=1.3, beta=12)
        if not ret:
            break
        res = model(f)
        display_frame(np.squeeze(res.render()))
        update_result(res)
    cap.release()
    is_camera_running = False

def stop_camera():
    global is_camera_running
    is_camera_running = False

# ====================== 安全关闭窗口 ======================
def on_close():
    stop_camera()
    # 安全关闭语音引擎
    global engine
    if engine is not None:
        try:
            engine.stop()
        except:
            pass
        engine = None
    root.destroy()

# ====================== 界面布局 ======================
title = tk.Label(root, text="🚀 交通标志智能识别系统", font=("微软雅黑", 22, "bold"), bg="#0a192f", fg="#64ffda")
title.pack(pady=20)

btn_frame = tk.Frame(root, bg="#0a192f")
btn_frame.pack(pady=5)

ttk.Button(btn_frame, text="🖼️ 识别图片", style="Tech.TButton", command=open_image).grid(row=0, column=0, padx=10)
ttk.Button(btn_frame, text="🎥 视频识别", style="Tech.TButton", command=open_video).grid(row=0, column=1, padx=10)
ttk.Button(btn_frame, text="📡 实时摄像头", style="Tech.TButton", command=lambda: [init_tts(), switch_camera()]).grid(row=0, column=2, padx=10)
ttk.Button(btn_frame, text="📊 导出结果", style="Tech.TButton", command=export_result).grid(row=0, column=3, padx=10)

frame_area = ttk.LabelFrame(root, text="实时识别画面", style="Tech.TLabelframe")
frame_area.pack(padx=25, pady=10, fill=tk.BOTH, expand=True)

result_area = ttk.LabelFrame(root, text="识别信息", style="Tech.TLabelframe")
result_area.pack(padx=25, pady=8, fill=tk.X)

result_text = tk.Text(result_area, height=5, font=("Consolas", 10), bg="#112238", fg="white", relief="solid", bd=1, insertbackground="white")
result_text.pack(padx=12, pady=12, fill=tk.X)

# 绑定关闭窗口事件
root.protocol("WM_DELETE_WINDOW", on_close)

# ====================== 运行 ======================
if __name__ == "__main__":
    root.mainloop()
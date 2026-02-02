import cv2
import numpy as np
from matplotlib import pyplot as plt
from scipy.signal import sosfilt, tf2sos
#from utilities.CV.filter_cv import *
import matplotlib.patches as patches
import pandas as pd
# from scipy.signal import tukey
# from scipy.signal import triang
# verbesserter Import, nicht mehr Original
try:
    # ältere/andere Exporte
    from scipy.signal import tukey, triang
except ImportError:
    # SciPy-Standardpfad über windows
    from scipy.signal.windows import tukey, triang
import math
import time

# von Janosch
def perf_sleep(seconds):
    clk = time.perf_counter()
    if seconds > 5e-3: # um aufrufe von perf_counter zu reduzieren: 1e-3
        time.sleep(seconds - 5e-3)
    while (time.perf_counter() - clk) < seconds:
        continue

def pick_lines_cv2(img, n):
    lines = []
    scale = 0.75 #0.5
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    # Callback-Funktion für Mausklicks
    def onclick(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:  # Linksklick
            lines.append(x)
            # vertikale Linie auf dem Bild einzeichnen
            cv2.line(display_img, (x, 0), (x, display_img.shape[0]), (0, 0, 255), 1)
            cv2.imshow("Stangen auswaehlen", display_img)

    display_img = img.copy()
    cv2.imshow("Stangen auswaehlen", display_img)
    cv2.setMouseCallback("Stangen auswaehlen", onclick)

    # Warten, bis n Linien ausgewählt wurden
    while len(lines) < n:
        cv2.waitKey(1)  # kleine Pause, um Events zu verarbeiten

    cv2.destroyAllWindows()
    return np.array(lines) / scale

def get_regionOfIntrest_trans_norm(img, x_line, line_width):
    # Linie extrahieren
    line = img[:, x_line - line_width // 2: x_line + line_width // 2]
    plt.figure()
    plt.imshow(line, cmap='gray')
    # horizontal mitteln
    line_mean = np.mean(line, axis = 1)
    '''
    lowcut = 0.01
    highcut =0.8
    b, a = butter(2, [lowcut, highcut], btype = 'band')
    line_filt = lfilter(b, a, line_mean)
    '''
    T1 = 0.5
    f1 = - T1 / (T1 + 1)
    b1 = [0, 1 - f1]
    a1 = [1, -f1]
    T2 = 10
    f2 = - T2 / (T2 + 1)
    b2 = [0, 1 - f2]
    a2 = [1, -f2]
    sos2 = tf2sos(b2, a2)
    line_filt = line_mean - sosfilt(sos2, line_mean)#lfilter(b2, a2, line_mean)
    line_norm = line_filt # (line_filt - np.mean(line_filt)) / np.std(line_filt)  # line_thresh / np.linalg.norm(line_thresh)
    line_thresh = line_threshold(line_norm.copy())

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1)
    ax1.plot(line_mean)
    ax1.set_title("mean")
    ax1.set_xlim(500, 700)
    ax2.plot(line_norm)
    ax2.set_title("norm")
    ax2.set_xlim(500, 700)
    ax3.plot(line_thresh)
    ax3.set_title("thresh")
    ax3.set_xlim(500, 700)
    plt.show()
    return line_thresh

def line_norm_from_mean(line_mean):
    return (line_mean - line_mean.min()) / (line_mean.max() - line_mean.min())

def cross_corr_test(line, ref):
    out = np.zeros_like(line)
    sigma_ref = np.std(ref)
    sigma_line = np.std(line)
    mean_ref = np.mean(ref)
    mean_line = np.mean(line)
    c = 1//(sigma_ref * sigma_line)
    for k in range(len(line)-ref.shape[0]):
        for i in range(ref.shape[0]):
            out[k] += c*(ref[i] - mean_ref)*(line[i+k]-mean_line)
    return out

def cv_trans(img_gray, ref, line, line_width):
    # get line (normalisiert)
    line_norm = get_regionOfIntrest_trans_norm(img_gray, line, line_width)
    # Cross-Correlation
    #corr = np.correlate(line_norm, ref, mode='valid')  # siehe oneNote
    corr = cross_corr_test(line_norm.copy(), ref)
    max_index = np.argmax(corr)
    return max_index, line_norm, corr

def set_gray_code(image):
    return 0

def get_bitbreite_graycode(img):
    pos = []
    scale = 0.75

    # Callback-Funktion für Mausklicks
    def onclick(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:  # Linksklick
            pos.append(int(x / scale))
            pos.append(int(y / scale))
            # punkte einzeichnen
            cv2.circle(display_img, (x, y), radius=2, color=(0, 255, 0), thickness=2)
            cv2.imshow("get_bitbreite_graycode", display_img)

    display_img = cv2.resize(img.copy(), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    cv2.imshow("get_bitbreite_graycode", display_img)
    cv2.setMouseCallback("get_bitbreite_graycode", onclick)

    # Warten, bis n Linien ausgewählt wurden
    while len(pos) < 4:
        cv2.waitKey(1)  # kleine Pause, um Events zu verarbeiten

    cv2.destroyAllWindows()
    offset = 0
    diff = 0
    if abs(pos[3]) >= abs(pos[1]):
        diff = abs(pos[3] - pos[1])
        offset = pos[1]
    else:
        diff = abs(pos[1] - pos[3])
        offset = pos[3]
    return offset, diff

def cv(img, ref):
    #Graustufen
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    #def Linie
    x_lines = pick_lines_cv2(img, 4)#anzahl zu wählender linien
    line_width = 10
    pos_t = []
    line_norm_t = []
    corr_t = []
    farben_plot = ['b','g','r','c','m','y','k','w']
    for line in x_lines:
        max_index, line_norm, corr = cv_trans(img_gray, ref, line, line_width)
        pos_t.append(max_index)
        line_norm_t.append(line_norm)
        corr_t.append(corr)

    w = ref.size

    fig,ax = plt.subplots()
    fig.set_dpi(300)
    ax.imshow(img_gray, cmap="gray")
    rect = patches.Rectangle((420, 635), 20, w, linewidth=0.5, edgecolor='red', facecolor='none')
    ax.add_patch(rect)

    plt.figure()
    plt.imshow(img_gray, cmap="gray")
    for i, pos_t_iter in enumerate(pos_t):
        plt.axhline(pos_t_iter, color = farben_plot[i], linewidth=0.5)
    for i, pos_stange in enumerate(x_lines):
        plt.axvline(pos_stange, color = farben_plot[i], linewidth=0.5)

    plt.figure()
    plt.imshow(ref[:, np.newaxis], cmap="gray", aspect="auto")

    plt.figure()
    plt.plot(ref)

    for i, line_norm_iter in enumerate(line_norm_t):
        plt.figure()
        plt.plot(line_norm_iter)
        plt.axvline(pos_t[i])
        plt.title("line_norm")

    for i, corr_iter in enumerate(corr_t):
        plt.figure()
        plt.plot(corr_iter)
        plt.axvline(pos_t[i])
        plt.title("corr")

    plt.show()

def cv_old(img):
    #Graustufen
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    #def Linie
    x_lines = pick_lines_cv2(img, 1)#anzahl zu wählender linien
    line_width = 10
    pos_t = []
    #line_norm_t = []
    #corr_t = []
    farben_plot = ['b','g','r','c','m','y','k','w']
    for line in x_lines:
        max_index, line_norm, corr = cv_trans(img_gray, ref, line, line_width)
        pos_t.append(max_index)
        line_norm_t.append(line_norm)
        corr_t.append(corr)

    w = ref.size

    fig,ax = plt.subplots()
    fig.set_dpi(300)
    ax.imshow(img_gray, cmap="gray")
    rect = patches.Rectangle((420, 635), 20, w, linewidth=0.5, edgecolor='red', facecolor='none')
    ax.add_patch(rect)

    plt.figure()
    plt.imshow(img_gray, cmap="gray")
    for i, pos_t_iter in enumerate(pos_t):
        plt.axhline(pos_t_iter, color = farben_plot[i], linewidth=0.5)
    for i, pos_stange in enumerate(x_lines):
        plt.axvline(pos_stange, color = farben_plot[i], linewidth=0.5)

    plt.figure()
    plt.imshow(ref[:, np.newaxis], cmap="gray", aspect="auto")

    plt.figure()
    plt.plot(ref)

    for i, line_norm_iter in enumerate(line_norm_t):
        plt.figure()
        plt.plot(line_norm_iter)
        plt.axvline(pos_t[i])
        plt.title("line_norm")

    for i, corr_iter in enumerate(corr_t):
        plt.figure()
        plt.plot(corr_iter)
        plt.axvline(pos_t[i])
        plt.title("corr")

    plt.show()

def wrap_phase(phase_m, gray_code_cut, gray_code): #TODO Rekursion ist tendenziell langsam!
    min = -2
    max = 2
    sum = phase_m + gray_code_cut - gray_code
    if sum > max:
        return wrap_phase(phase_m - 4, gray_code_cut, gray_code)
    elif sum < min:
        return wrap_phase(phase_m + 4, gray_code_cut, gray_code)
    else:
        return sum

def get_T_s(img):
    pos = []
    scale = 1.5
    # Callback-Funktion für Mausklicks
    def onclick(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:  # Linksklick
            pos.append(int(x / scale))
            pos.append(int(y / scale))
            # punkte einzeichnen
            cv2.circle(display_img, (x, y), radius=2, color=(0, 255, 0), thickness=2)
            cv2.imshow("get_T_s", display_img)

    display_img = cv2.resize(img.copy(), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    cv2.imshow("get_T_s", display_img)
    cv2.setMouseCallback("get_T_s", onclick)

    # Warten, bis n Linien ausgewählt wurden
    while len(pos) < 4:
        cv2.waitKey(1)  # kleine Pause, um Events zu verarbeiten

    cv2.destroyAllWindows()
    return abs(pos[2] - pos[0])

def get_xywh(img, xywh):
    x_list, y_list, w_list, h_list = [], [], [], []
    for item in xywh:
        x = int(round(item[0].item()))
        y = int(round(item[1].item()))
        w = item[2].item()
        h = item[3].item()
        x_list.append(x)
        y_list.append(y)
        w_list.append(w)
        h_list.append(h)
        #cv2.circle(img, (x, y), 2, (255, 0, 0), 2)
    #cv2.imshow('Mittelpunkte Figuren', img)
    #cv2.waitKey(0) #wartet auf tasteneingabe zum beenden
    #cv2.destroyAllWindows()
    return x_list, y_list, w_list, h_list

def gray_to_angle(gray, n_b):
    binary = gray[0]
    bit = binary
    for i in range(1, len(gray)):
        bit = bit ^gray[i] # neuse bit bestimmen
        binary = (binary << 1) | bit # bitzahl schift und neues bit anhängen
    angle = binary / (2 ** n_b) * 360
    return angle

def decode_grycode(gray_code): # TODO von WIkipedia
    res  = gray_code
    mask = gray_code  # Die Bitmaske ist der Gray-Code res mit einer Rechtsverschiebung der Bits

    while (mask):           # Solange nicht alle gesetzten Bits nach rechts verschoben sind und der Wert ungleich 0 ist ...
        mask >>= 1          # Rechtsverschiebung um 1 Bit
        res  ^= mask        # Exklusives Oder mit der Bitmaske
    return res

def cv_rot_phase(line):
    N = len(line)
    x = np.arange(N)
    F = np.sum(line * np.exp(-2j * np.pi * x / T_s)) # dFT
    phase = np.angle(F)

    # Phase innerhalb der Periode
    phase = np.angle(F) + 1.084170077662747 # (-pi, pi]

    angle = phase / (2 * np.pi) * 360 / 8 # 8 weil barcode sich 8 mal pro umdrehung wiederholt
    return angle

    # Umrechnung in Winkel
    theta = phase / (2 * np.pi) * 360.0

    print("Kontinuierlicher Winkel:", theta)

def combine_angle_gray_phase_og(angle_gray, phase):
    phase_shift = phase + 3.7201937622608217
    phase_wraped = wrap_to(phase_shift + 8, -8, 8)
    phase_scaled = phase_wraped / 8 * 45 / 2
    angle_combined = 360 - angle_gray + phase_scaled
    return angle_combined, phase_scaled

# TODO generiert TODO Pandas nicht installiert?
def save_ax(lines, filename):
    data = {}
    for i, line in enumerate(lines):
        xy = line.get_xydata()
        data[f"x{i}"] = xy[:, 0]
        data[f"y{i}"] = xy[:, 1]

    df = pd.DataFrame(data)
    df.to_csv(filename, index=False)

def angle_from_vernier(phase_1, phase_2, amp):
    phase_diff = phase_2 - phase_1
    if phase_diff < 0:
        phase_diff += amp
    return phase_diff

#TODO besser nicht rekursiv? TODO robost gegen fehler machen!
def wrap_to_with_shift(val, min, max, shift): #TODO Rekursion ist tendenziell langsam!
    if val > max:
        return wrap_to(val - shift, min, max)
    elif val < min:
        return wrap_to(val + shift, min, max)
    else:
        return val

#TODO besser nicht rekursiv?
def wrap_to(val, min, max): #TODO Rekursion ist tendenziell langsam!
    range = max - min
    if val > max:
        return wrap_to(val - range, min, max)
    elif val < min:
        return wrap_to(val + range, min, max)
    else:
        return val

# TODO generiert
def rife_vincent(N, k=3):
    """
    Rife-Vincent Fenster, Class I, Ordnung k
    N = Länge
    k = Ordnung (1= Rechteck, 2=Hann, 3=ähnlich Blackman)
    """
    n = np.arange(N)
    w = np.zeros(N)
    for m in range(1, k):
        w += (np.cos(2*np.pi*m*n/(N-1))) / m
    w = 1 - w/(k-1)
    return w

def systematic_shift_correction_cos(shift, f):
    shift_mod = np.mod(shift, 1/f)
    corrected = shift_mod + 0.3 * math.cos(2 * np.pi * f * shift_mod * f + 1)
    return corrected

# wenn Pixelbreite w von Muster (breite ein weißer und ein schwarzer streifen) bekannt -> f = 1/w
# wenn k aus FFT -> f = k/N
# N ist breite des auschnitttes in pixel
def phase_of_main_frequenz(line, f):
    line_ac = line - line.mean()
    #window = np.hanning(len(line_ac)) # TODO wie wird rand am besten gehandelt?
    #window = np.bartlett(len(line_ac))
    window = triang(len(line_ac))
    #window = rife_vincent(len(line_ac))
    #window = np.blackman(len(line_ac))
    line_window = line_ac * window
    n = np.arange(len(line_ac))
    dft_f = np.dot(line_window, np.exp(-2j * np.pi * f * n))
    phase_f = np.angle(dft_f)
    # amp_f = np.abs(dft_f) / hann_window.sum()
    shift_f = (- phase_f) / (2 * np.pi * f)
    return systematic_shift_correction_cos(shift_f, f)

def phase_of_main_frequenz_ohne_window(line, f):
    line_ac = line - line.mean()
    n = np.arange(len(line_ac))
    dft_f = np.dot(line_ac, np.exp(-2j * np.pi * f * n))
    phase_f = np.angle(dft_f)
    # amp_f = np.abs(dft_f) / hann_window.sum()
    shift_f = (- phase_f) / (2 * np.pi * f)
    return shift_f

# TODO generiert #TODO einbinden
def find_inner_corner_2x2(image: np.ndarray) -> np.ndarray:
    """
    Findet die einzige innere Ecke (Mittelpunkt) eines 2x2 Checkerboards subpixelgenau.
    Erwartet ein Graustufen- oder Farbbild als Input.

    Rückgabe:
        np.ndarray mit Shape (1,1,2), d.h. kompatibel zu cv2.findChessboardCorners.
        None, wenn nichts gefunden.
    """

    # Falls Farbbild: in Graustufen wandeln
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # Binarisieren
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Größte Kontur suchen
    contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    c = max(contours, key=cv2.contourArea)

    # Minimales umschreibendes Rechteck
    rect = cv2.minAreaRect(c)
    box = cv2.boxPoints(rect)
    box = np.float32(box)

    # Mittelpunkt berechnen
    center = np.mean(box, axis=0).reshape(1, 1, 2)

    # Subpixel-Verfeinerung um den Mittelpunkt herum
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    refined = cv2.cornerSubPix(
        gray,
        np.float32(center),
        winSize=(5, 5),
        zeroZone=(-1, -1),
        criteria=criteria,
    )

    return refined


# TODO generiert
def get_corners_4_4(img):
    h, w = img.shape[:2]

    # Regionen der 4 Ecken: (x, y, Breite, Höhe)
    regions = [
        (0, 0, w // 2, h // 2),  # oben links
        (w // 2, 0, w // 2, h // 2),  # oben rechts
        (0, h // 2, w // 2, h // 2),  # unten links
        (w // 2, h // 2, w // 2, h // 2)  # unten rechts
    ]

    centers = []

    for (x, y, rw, rh) in regions:
        roi = img[y:y + rh, x:x + rw]
        ret, corners = cv2.findChessboardCorners(roi, (4, 4))
        if ret:
            # Mittelpunkt in Bildkoordinaten
            center = corners[0][0] + np.array([x, y])
            centers.append(tuple(center.astype(int)))

    return centers

# TODO generiert, muss noch getestet werden
def find_corner_markers(img, debug=False):
    """
    Findet die 4 Eck-Marker (runde Punkte/Kreise) im Bild und gibt ihre Pixelkoordinaten
    subpixel-genau zurück. Erwartet hohen Kontrast.

    Rückgabe:
        corners (np.ndarray): Array (4,2) [x,y] der Marker
                              sortiert in Reihenfolge: [oben-links, oben-rechts, unten-links, unten-rechts]
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img

    # Threshold mit Otsu
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Blob-Detector
    params = cv2.SimpleBlobDetector_Params()
    params.filterByArea = True
    params.minArea = 20
    params.maxArea = 2000
    params.filterByCircularity = True
    params.minCircularity = 0.5
    detector = cv2.SimpleBlobDetector_create(params)

    keypoints = detector.detect(th)
    if len(keypoints) < 4:
        raise RuntimeError(f"Nur {len(keypoints)} Marker gefunden, mindestens 4 erwartet!")

    pts = np.array([kp.pt for kp in keypoints], dtype=np.float32)  # (N,2)

    # 4 Eckpunkte aus den erkannten Punkten bestimmen
    rect = cv2.minAreaRect(pts)
    box = cv2.boxPoints(rect).astype(np.float32)

    # sortieren: oben-links, oben-rechts, unten-links, unten-rechts
    s = box.sum(axis=1)
    diff = np.diff(box, axis=1)

    ordered = np.zeros((4, 2), dtype=np.float32)
    ordered[0] = box[np.argmin(s)]  # oben-links
    ordered[2] = box[np.argmax(s)]  # unten-rechts
    ordered[1] = box[np.argmin(diff)]  # oben-rechts
    ordered[3] = box[np.argmax(diff)]  # unten-links

    # Subpixel-Verfeinerung
    # Erwartet Input als (N,1,2)
    corners = ordered.reshape(-1, 1, 2).astype(np.float32)
    termcrit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001)
    cv2.cornerSubPix(gray, corners, winSize=(5, 5), zeroZone=(-1, -1), criteria=termcrit)

    refined = corners.reshape(-1, 2)

    if debug:
        dbg = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        for (x, y) in refined.astype(int):
            cv2.circle(dbg, (x, y), 5, (0, 0, 255), -1)
        cv2.imshow("Detected Corners", dbg)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return refined

# TODO generiert
def select_barcode_region_cv2(img):
    """
    Öffnet ein Bild und erlaubt die Auswahl eines Barcode-Bereichs über OpenCV.

    Args:
        img

    Returns:
        tuple: (x, y, w, h) des ausgewählten Rechtecks.
    """
    if img is None:
        raise FileNotFoundError(f"Bild unter {image_path} nicht gefunden.")

    # OpenCV-Funktion für Auswahl
    r = cv2.selectROI("Wähle Barcode aus", img, showCrosshair=True, fromCenter=False)
    cv2.destroyAllWindows()
    return r  # x, y, w, h
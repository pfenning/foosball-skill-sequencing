# run_cv(img, ts, cfg, state) # OHNE KAMERA


class State:
    def __init__(self, state: int = 0) -> None:



# Bildverarbeitung von img
def run_cv(img, timestamp_img):
    """
    Bildverarbeitung vom img
    :param img:
    :param timestamp_img:
    :return:
    """
    global stangen_namen_arr, messwerte_stangen, messwerte_stangen, count_img_messpunkte, count_show_angle, show_angle, n_detected_rods

    # ==== Ergebnisse YOLO ====
    if yolo_on:
        observation = detector.get_observation(img)
        results = observation['detection_result']
        boxes = results[0].boxes.xywh.cpu().numpy()
        cls = results[0].boxes.cls.cpu().numpy()
        conf = results[0].boxes.conf.cpu().numpy()

        # Ball
        ball_idx = np.where(cls == 1)[0]
        ball_pos = None
        if len(ball_idx) > 0:
            print(f"mehrere bälle {len(ball_idx)}")
            best_ball_idx = ball_idx[np.argmax(conf[ball_idx])]
            ball_pos = boxes[best_ball_idx]
            if show_all_balls:
                img_draw = img.copy()
                for idx in ball_idx:
                    x_c, y_c, w, h = boxes[idx]  # YOLO-Format
                    x_min = int(x_c - w / 2)
                    y_min = int(y_c - h / 2)
                    x_max = int(x_c + w / 2)
                    y_max = int(y_c + h / 2)
                    cv2.rectangle(img_draw, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
                cv2.imshow("Bälle", cv2.resize(img_draw, (0, 0), fx=0.5, fy=0.5))
                cv2.waitKey(0)

        # Stangen
        marker_idx = np.where(cls == 0)[0]
        marker_pos = None  # zugriff: [stangen, xywh]
        if len(marker_idx) > 0:
            sorted_marker_idx = marker_idx[
                np.argsort(conf[marker_idx])[::-1]]  # sortiert nach aufsteigender reihenfolge und kehrt dann um
            idx_best_conf = sorted_marker_idx[:n_detected_rods]
            marker_pos = boxes[idx_best_conf]
            # nach x sortieren
            marker_pos = marker_pos[np.argsort(marker_pos[:, 0])]

    # ==== Klassische Bildverarbeitung ====
    # TODO Funktionen um einzelne parameter neu zu bestimmen (nicht dokumentiert)
    # o_m, s_m = get_bitbreite_graycode(img)
    # T_s = get_T_s(img)
    # x_lines = pick_lines_cv2(img, 5)  # n anzahl zu wählender linien # x position der stangen auswählen
    # points = pick_points(img, 4)
    # H = get_H(img)

    img_plot_messpunkte_gray = np.array([[]])
    if show_messpunkte_img_on:
        img_plot_messpunkte_gray = img.copy()
        if yolo_on:
            x_c, y_c, w, h = ball_pos  # YOLO-Format
            x_min = int(x_c - w / 2)
            y_min = int(y_c - h / 2)
            x_max = int(x_c + w / 2)
            y_max = int(y_c + h / 2)

            cv2.rectangle(img_plot_messpunkte_gray, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
    for idx_stange, name_stange in enumerate(stangen_namen_arr):
        if yolo_on and (len(marker_pos) == 5):
            pos_t_pixel = marker_pos[
                idx_stange, 1]  # in Pixel
        else:
            pos_t_pixel = 0
        # pos_t_pixel = round(- (pos_t[idx_stange].item() / 0.7659 * 1000) + 540) # TODO
        angle_mess, angle_gray, angle_gray_cut, phase_1, translation_corr, translation_corr_interpoliert = CV_stange(
            img, pos_t_pixel,
            x_lines[idx_stange], idx_stange,
            img_plot_messpunkte_gray)
        if plot_on:
            messwerte_stangen[name_stange]["angle_mess"].append(angle_mess)
            messwerte_stangen[name_stange]["angle_gray"].append(angle_gray)
            messwerte_stangen[name_stange]["angle_gray_cut"].append(angle_gray_cut)
            messwerte_stangen[name_stange]["trans_mess"].append(
                pos_t_pixel)
            messwerte_stangen[name_stange]["translation_corr_interpoliert"].append(translation_corr_interpoliert)
            messwerte_stangen[name_stange]["time"].append(timestamp_img)
    if show_messpunkte_img_on:
        if count_img_messpunkte == 10:  # nur jedes 10 bild wird angezeigt
            show_img(img_plot_messpunkte_gray, 'messpunkte graycode')
            if save_img_messpunkte:
                img_messpunkte_list.append(img_plot_messpunkte_gray)
            cv2.waitKey(1)
            count_img_messpunkte = 0
            count_show_angle += 1
    count_img_messpunkte += 1




# # ZIEL
# def run_cv(img_mono, timestamp, cfg, state):
#     ...
#     result = "result"
#     return result, state

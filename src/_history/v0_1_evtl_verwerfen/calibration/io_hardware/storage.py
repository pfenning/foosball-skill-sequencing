# read_img,write_img, pfad-handling
# CSV/JSON/Images schreiben, Run-Verzeichnis

"""
Diese Listen/Counter gehören in den Run-Output (Meta), nicht in config/*.json:
    t_diff_list, img_timestamp_list, sleep_time_list
    img_list, img_messpunkte_list, img_counter
    frame, t_last
    messwerte_stangen (das ist Ergebniscontainer, nicht Konfig)
Best practice: storage.py erzeugt runs/<run_id>/meta/metadata.json und runs/<run_id>/rod_states.csv.
"""

output = {
    "t_diff_list": [],
    "img_timestamp_list": [],
    "sleep_time_list": [],
    "img_list": [],
    "img_messpunkt_list": [],
    "img_counter_list": [],
    "frame": [],
    "t_last": [],
}

results = "messwerte_stangen" # Ergebniscontainer, nicht output
das ist quasi ein Adapter der die Legacy-Outputs in neues Format bringen

Das "Wrapper"-Prinzip:
    Da Legacy-Code oft spröde Schnittstellen hat, baue kleine "Übersetzer" (Wrapper). Wenn die Legacy-Kalibrierung zum Beispiel ein seltsames Textformat ausgibt, sollte ein Script in 01_calibration dieses sofort in ein standardisiertes Format (z. B. JSON oder YAML) umwandeln, mit dem die restlichen Blöcke (02-06) arbeiten.

Abhängigkeiten isolieren:
    Falls der Legacy-Code spezielle alte Libraries benötigt, versuche diese in der Dokumentation klar zu trennen, damit sie später nicht die Performance der Simulation (Block 05) bremsen.

Grenze ziehen:
    Versuche ab Block 03 (Post-Processing) so zu tun, als gäbe es den Legacy-Code nicht mehr. Block 03 sollte nur noch auf die Daten zugreifen, die Block 01 und 02 produziert haben. Das nennt man "Decoupling" (Entkopplung).
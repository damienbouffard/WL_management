# Lake regulation: documents read, limits used and what is missing

Date of reading: 24 December 2026. All numbers below were read in the files of `data/Level0/regulation/`; the limits are in `data/Level1/regulation/lake_limits_2026-12-24.csv` (column `source_file`, column `status`). The analysis is `src/lake_limits_compliance.py`; the report section is 5.11 of `documents/2026-12-24_report_wl_management.pdf`.

## Documents read

| File | Content | How it was read |
|---|---|---|
| `Zürichseeregulierung_Reglement.pdf` | Regulation of 1977 for Zürichsee: chart of the regulation lines (30 to 230 m3/s by day and level), drawdown limit, four rules (threshold 406.15 m, steps of 5 or 10 m3/s, Limmat at Unterhard at most 600 m3/s, emergency deviations) | scanned chart, read from the image; chart values read to about 0.02 m |
| `seeregulierung_zurichsee.pdf` (= `2020-06_BAFU_Seeregulierung_Zuerichsee.pdf`), `Fq1tX3-seeregulierung_zuerichsee_merkblatt.pdf` | BAFU fact sheets of June 2020 and September 2014 | text |
| `seeregulierung_thunersee.pdf`, `_brienzersee.pdf`, `_jurarandseen.pdf`, `_lagensee.pdf`, `_luganersee.pdf`, `_vierwaldstattersee.pdf`, `_zugersee.pdf` | BAFU fact sheets 2020 | text |
| `L_2_15_03.pdf` | Geneva regulation RMORN of 17 September 1997 (version of 4 September 2018): levels by month, 50 and 550 m3/s, anticipation | text, complete |

## Graphics in the fact sheets (read from the images, not from the text)

- BAFU hazard stages 1 to 5 of the lake level (flood warning levels): `data/Level1/regulation/lake_hazard_levels_2026-12-24.csv`, ten lakes, read by colour boundaries of the level bar (accuracy 0.03 to 0.05 m; printed values such as the flood limit agree). No bar exists for Léman and Zürichsee beyond the table (Zürichsee has one), nor for the lakes without a fact sheet.
- Lago Maggiore: seasonal regulation band by month (upper winter limit Nov-Mar, summer limit Apr-Oct, boundaries +-1 month).
- Brienzersee: outflow with open gates 40 m3/s at 563.00 m and 225 m3/s at 565.00 m.
- Lugano and Zug bars were read with a larger uncertainty (+-0.05 m).
- The hazard stages are used in `src/dashboard/build_forecast.py` (columns `hz_ctrl`, `hz_max`) and shown in the lake forecast of the dashboard.

## Not used

A winter band of 405.60 to 405.80 m at Zürichsee (BAFU news, search result) and 440 m3/s of the Aare at Bern (teaching site) are not in the documents above and are marked "reported" in the table. They are not used.

## Search of the web (24 December 2026)

- The BAFU pages "Regulierreglemente" and "Wichtige Seeregulierungen" list exactly eight PDFs: the fact sheets already in the folder (Jura lakes, Zürichsee, Langensee, Vierwaldstättersee, Luganersee, Thunersee, Zugersee, Brienzersee). They state that Bodensee and Walensee are not regulated. Léman has no PDF there (operator: Seujet dam, Geneva).
- Further documents exist but the servers refuse automatic access (HTTP 403 from this sandbox); they can be saved in a browser and put into `data/Level0/regulation/`:
  - Thunersee: AWA "Hochwasserschutz am Thunersee" 2010, `https://www.bvd.be.ch/content/dam/bvd/dokumente/de/awa/wasser/gew%C3%A4sserregulierung/thunersee/awa-fakten-hochwasserschutz-thunersee-2010-de.pdf`; AWA info sheet on the lake level `.../thunersee/awa-infoblatt-bedeutung-seepegel-beo-de.pdf`; federal flood warning sheet `https://www.hochwasser-be.ch/rm_aare/beo/Seeregulierung_Hochwasser_Thunersee.PDF`.
  - Jura lakes: AWA "Regulierung der Jurarandseen" 2012 `.../jurarandseen/awa-fakten-regulierung-jurarandseen-2012-de.pdf`; Port weir brochure `.../jurarandseen/awa-broschuere-regulierwehr-port-de.pdf`.
  - Brienzersee: AWA 2014 `.../brienzersee/awa-fakten-regulierung-brienzersee-2014-de.pdf`.
  - Vierwaldstättersee: the regulation text SRL 764, `https://srl.lu.ch/app/de/texts_of_law/764`, and the environmental monitoring report of the Reusswehr (vif.lu.ch).
  - Lago Maggiore and Lugano: pages and documents of the Canton Ticino (`www4.ti.ch/dt/dc/uca/temi/corsi-dacqua/gestione-delle-acque/regolazione-e-gestione-laghi/`) and of the Consorzio del Ticino (`ticinoconsorzio.it`, regulation page and the 2016 document on the summer rule).
  - Léman: Geneva documents and the intercantonal act of 1984 (`ge.ch`, `vhg.ch`).
- The regulation diagrams themselves (Thun, Jura lakes, Lugano, Vierwaldstättersee relation, Maggiore) do not appear in any open document found; they probably exist only in the regulation texts held by the cantons.
- Figures seen only in search results are in the limits table as "reported" and not used (Thun 350 m3/s at 557.80 m with the tunnel, Maggiore band dates 16 March to 31 October, Vierwaldstättersee regulator P+I+D).

## Missing (download, then give to Claude)

1. Zürichsee: nothing missing, but the chart must be digitized (a task, not a download). The Hochwasserschutz Sihl/Zürichsee/Limmat report (AWEL 2012) would give the pre-lowering rules.
2. Thunersee: Regulierreglement 1998, exemption of 8 March 2006, operating rule of 2009 for the relief tunnel (Canton of Bern, AWA).
3. Brienzersee: AWA report "Regulierung Brienzersee" (2014).
4. Bielersee, Neuchâtel, Murten: Regulierreglement 1980/82 of the Juragewässerkorrektion with the daily regulation diagram.
5. Léman: operating rules of the Seujet and Verbois operators; Emosson convention (art. 10).
6. Lago Maggiore: regulation of the Consorzio del Ticino and the Swiss-Italian agreement.
7. Lago di Lugano: Linienreglement (outflow by level and day) and the treaty SR 0.721.325.
8. Vierwaldstättersee: Wehrreglement (relation of outflow to level in the tolerance band).
9. Zugersee: internal regulation of the canton of Zug.
10. Sempacher-, Hallwiler-, Baldegger-, Ägerisee, Sarnersee, Lac de Joux: no document found. Walensee and Bodensee are not regulated (BAFU).

## Findings from the record 2000-2026

Limits are soft: upper limits are exceeded in floods (Zürichsee 8 days above 406.60 m, Thunersee 26 days above 558.30 m, Maggiore 31 days above 195.50 m), lower limits in droughts (Zürichsee 61 days below 405.45 m; exceptions not checked against cantonal notices). Léman: monthly level of article 2 within 10 cm on 55 % of days. Zürichsee outflow below 29 m3/s on 0.7 % of days. Vierwaldstättersee inside the tolerance band on 74 % of days.

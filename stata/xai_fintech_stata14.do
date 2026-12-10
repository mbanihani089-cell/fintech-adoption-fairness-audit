* =====================================================================
* XAI for FinTech Adoption: econometric part in Stata 14
* Inputs: model_data_2024.csv (built by the user from Findex, see README)
*         and segment_assignments_2024.csv (data/ folder of this repository)
* Reproduces: Table 5 (FE logit + AMEs), segment profiles (Table A2),
*             regional means (Table 10, first columns), scam logit (Table 9C)
* Not possible in Stata 14: LightGBM, SHAP, fairness audit, latent class
* (gsem lclass needs Stata 15+). These stay in Python.
* =====================================================================
clear all
set more off
global DIR "path/to/your/folder"   // folder holding model_data_2024.csv and data/segment_assignments_2024.csv
cd "$DIR"
capture log close
log using "stata14_results.log", replace text

* ---------- 1. Load and merge ----------------------------------------
import delimited using "segment_assignments_2024.csv", clear varnames(1)
keep wpid_random economycode segment segment_id
tempfile seg
save `seg'

import delimited using "model_data_2024.csv", clear varnames(1)
merge 1:1 wpid_random economycode using `seg', keep(match) nogen
encode economycode, gen(cid)
encode regionwb, gen(region)
count                                   // expect 79,361
codebook cid, compact                   // expect 79 economies

* ---------- 2. Labels ------------------------------------------------
label define educl 1 "Primary or less" 2 "Secondary" 3 "Tertiary"
label values educ educl
label var merchantpay_dig "Digital merchant payment"
label var con21 "Received scam call/text"
label var con22 "Sent money to a scammer"

* ---------- 3. Descriptives (economies weighted equally) -------------
* Findex weights sum to n within each economy, so pooled means weight
* every economy about equally.
mean account anydigpayment merchantpay_dig [pw=wgt]

* Population weights (optional): need adult population per economy.
* If you have pop_adult, uncomment:
* bysort cid: egen double sw = total(wgt)
* gen double pw = wgt*pop_adult/sw

* ---------- 4. Segment profiles (Table A2) ---------------------------
local prof acct_fin acct_mobile debit_card saved borrowed wage_digital ///
    wage_cash transfer_digital agri_cash utility_digital utility_cash   ///
    remit_account has_phone smartphone internet_7d merchantpay_dig      ///
    anydigpayment female poor40 rural
tabstat `prof' [aw=wgt], by(segment) stat(mean) nototal format(%5.3f) longstub
tab segment [aw=wgt]

* ---------- 5. FE logit with clustered SEs (Table 5) -----------------
* Binary regressors enter as factors (i.) so margins reports the
* discrete 0-to-1 change, as in the paper, not a derivative.
logit merchantpay_dig i.female age i.educ i.inc_q i.in_workforce i.rural     ///
      i.acct_fin i.acct_mobile i.debit_card i.has_phone i.smartphone      ///
      i.internet_7d i.saved i.borrowed i.wage_digital i.utility_digital   ///
      i.remit_account i.cid [pw=wgt], vce(cluster cid)
estimates store fe
logit, or                                   // odds ratios
* Average marginal effects (delta method, clustered VCE)
margins, dydx(female age educ inc_q in_workforce rural acct_fin    ///
       acct_mobile debit_card has_phone smartphone internet_7d       ///
       saved borrowed wage_digital utility_digital remit_account)

* ---------- 6. Scam exposure by segment (Table 9, Panel C) -----------
tabstat con21 con22 [aw=wgt] if has_phone==1, by(segment) stat(mean)
logit con21 ib1.segment_id female age i.educ i.inc_q rural i.cid    ///
      [pw=wgt] if has_phone==1, vce(cluster cid) or

* ---------- 7. Regional means (Table 10) -----------------------------
tabstat merchantpay_dig [aw=wgt], by(region) stat(mean n)
tab region segment [aw=wgt], row nofreq

* ---------- 8. Export Table 5 (optional; ssc install estout) --------
* esttab fe using "table5_felogit.rtf", eform se star(* .10 ** .05 *** .01) ///
*     drop(*.cid) replace

log close

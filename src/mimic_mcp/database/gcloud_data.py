from contextvars import ContextVar

client = None
query_client = ContextVar("mimiciv_query_client", default=None)


def get_client():
    """Resolve an explicitly configured per-server or injected database client."""
    local_client = query_client.get()
    if local_client is not None:
        return local_client
    if client is None:
        raise ValueError("No MIMIC data source configured; start the MCP server with --local-data-path")
    return client

# HOSP tables analysis:
#
# admissions -> patient admissions data subject_id, hadm_id (used to track admission end to end), admission_type, admission_location, admittime, dischtime, discharge_location
# diagnoses_icd -> diagnoses for each admission (hadm_id) with ICD codes
# d_hcpcs -> procedure, services, supplies mapping from codes to descriptions (HCPCS = Healthcare Common Procedure Coding System)
#  d_icd_diagnoses -> diagnostics id to actual disease description
# d_icd_procedures -> procedure id to actual procedure description
# d_labitems -> lab test item id to actual test description
# drgcodes -> diagnosis related group codes for each admission (hadm_id) with DRG codes: hospital reimbursement, case classification, resource utilization
# emar -> emergency department documentation that medication. Columns subject_id, hadm_id, emar_id, poe_id, pharmacy_id, charttime, medication, event_txt, scheduletime
# emar_detail -> emergency department data of the actual administrated medication. Columns: subject_id, emar_id, emar_seq, administration_type, pharmacy_id, dose_due, dose_due_unit, dose_given, dose_given_unit, product_code, product_Description, route
# hcpcsevents ->  r Healthcare Common Procedure events to patient subject_id, hadm_id, chartdate, hcpcs_cd, short_description 
# labevents -> laboratory results, can map using labevent_id, subject_id, itemid, hadm_id, charttime, value, etc
# microbiologyevents -> microbiology results, can map using subject_id, hadm_id, charttime, micro_specimen_id, spec_itemid, test_name, comments, org_itemid
# omr -> patient biochemistry results like weights, bp, bmi etc. Columns: subject_id, chartdate, result_name, result_value, seq_num. It's a bummer we don't have a hadm_id and we need to sort by seq_num....
# patients -> patient list, including death time. Can be used to see failed treatment plans. Columns: subject_id, anchor_age, gender, dod
# pharmacy -> yet another mapping between patients and administrated medication. It contains medication orders, not administration. Columns: subject_id, hadm_id, pharmacy_id, poe_id, starttime, medication, status, route
# poe -> Order event per patient. Columns: poe_id, poe_seq, subject_id, hadm_id, ordertime
# poe_detail -> details per order event. Columns: poe_id, poe_seq, subject_id, field_name, field_value
# prescriptions -> medication prescriptions per patient. Not necessarily something that was yet given to the patient. Columns: subject_id, hadm_id, pharmacy_id, poe_id, poe_seq, order_provider_id, starttime, drug_type, drug etc
# procedures_icd -> mapping between procedures over patient. Columns: subject_id, hadm_id, seq_num, icd_code, chartdate
# provider -> list of providers. Just one column, provider_id, not really helpful for us
# services -> list of services and transitions. State transition table. Columns: subject_id, hadm_id, transfertime, prev_service, curr_service
# transfers -> list of patient transfers. Columns: subject_id, hadm_id, eventtype, careunit.


# ICU tables analysis:
# caregiver -> list of caregivers. Just an caregiver_id, nothing useful
# chartevents -> List of events. (vitals) Can be any type of events like temperature increasing etc.  Columns: subject_id, hadm_id, stay_id, caregiver_id, charttime, itemid, value..
# d_items -> Mapping of of items to labels, highs and lows etc. Columns: itemId, label, etc.
# datetimeevents -> Time when event occurent. Columns: subject_id, hadm_id, stay_id,first_careunit, last_careunit, inttime, outtime, los(lenght of stay)
# icustays -> ICU stays information. Columns: subject_id, hadm_id, stay_id, intime, outtime, los    
# ingredientevents -> Medication composition data. Columns: subject_id, hadm_id, stay_id, amount, starttime, endtime
# inputevents ->  even more applied medication data. The things administrated to the patient
# outputevents -> even more applied medication data. Substances coming out of the patient
# procedureevents -> list of procedures that were applied to the patient. Columns: subject_id, hadm_id, stay_id, starttime, itemid, value, location, locationcategory, orderid

# patients
#     |
#     |
# admissions
#     |
#     |
#     +----------------+
#     |                |
# diagnoses_icd    procedures_icd
#     |
#     |
#     +----------------+
#                      |
#                   icustays
#                      |
#        +-------------+-------------+
#        |             |             |
#  chartevents   inputevents   outputevents
#        |
#     d_items

def get_diagnoses_with_descriptions(subject_id, hadm_id):
    """Get all diagnoses for a patient with disease descriptions."""
    query = f"""
    SELECT 
      di.subject_id,
      di.hadm_id,
      di.seq_num,
      di.icd_code,
      di.icd_version,
      d.long_title as disease_name
    FROM `physionet-data.mimiciv_3_1_hosp.diagnoses_icd` di
    LEFT JOIN `physionet-data.mimiciv_3_1_hosp.d_icd_diagnoses` d
      ON di.icd_code = d.icd_code 
      AND di.icd_version = d.icd_version
    WHERE di.subject_id = {subject_id} AND di.hadm_id = {hadm_id}
    ORDER BY di.seq_num
    """
    return get_client().query(query).to_dataframe()


def get_procedures_with_descriptions(subject_id, hadm_id, start_time=None, end_time=None):
    """Get procedures with descriptions for a patient."""
    time_filter = ""
    if start_time and end_time:
        time_filter = f" AND pi.chartdate BETWEEN DATE('{start_time}') AND DATE('{end_time}')"
    elif start_time:
        time_filter = f" AND pi.chartdate >= DATE('{start_time}')"
    elif end_time:
        time_filter = f" AND pi.chartdate <= DATE('{end_time}')"

    query = f"""
    SELECT
      pi.subject_id,
      pi.hadm_id,
      pi.icd_code,
      p.long_title as procedure_name,
      pi.chartdate
    FROM `physionet-data.mimiciv_3_1_hosp.procedures_icd` pi
    LEFT JOIN `physionet-data.mimiciv_3_1_hosp.d_icd_procedures` p
      ON pi.icd_code = p.icd_code
    WHERE pi.subject_id = {subject_id} AND pi.hadm_id = {hadm_id}
      {time_filter}
    """
    return get_client().query(query).to_dataframe()


def get_prescribed_medication(subject_id, hadm_id, start_time=None, end_time=None):
    """Get medications administered in admissions for a patient."""
    time_filter = ""
    if start_time and end_time:
        time_filter = f" AND starttime BETWEEN DATETIME('{start_time}') AND DATETIME('{end_time}')"
    elif start_time:
        time_filter = f" AND starttime >= DATETIME('{start_time}')"
    elif end_time:
        time_filter = f" AND starttime <= DATETIME('{end_time}')"

    query = f"""
    SELECT
        pharmacy_id,
        poe_id,
        order_provider_id,
        poe_seq,
        starttime,
        stoptime,
        drug_type,
        drug,
        formulary_drug_cd,
        prod_strength,
        route,
        doses_per_24_hrs,
        form_unit_disp
    FROM `physionet-data.mimiciv_3_1_hosp.prescriptions`
    WHERE subject_id = {subject_id} AND hadm_id = {hadm_id}
      {time_filter}
    ORDER BY poe_seq ASC
    """
    return get_client().query(query).to_dataframe()


def get_abnormal_lab_results(subject_id, hadm_id, start_time=None, end_time=None, limit=500):
    """Get abnormal lab results for a patient admission."""
    time_filter = ""
    if start_time and end_time:
        time_filter = f" AND le.charttime BETWEEN DATETIME('{start_time}') AND DATETIME('{end_time}')"
    elif start_time:
        time_filter = f" AND le.charttime >= DATETIME('{start_time}')"
    elif end_time:
        time_filter = f" AND le.charttime <= DATETIME('{end_time}')"

    query = f"""
    SELECT
      le.subject_id,
      le.hadm_id,
      le.itemid,
      d.label,
      d.fluid,
      d.category,
      le.charttime,
      le.value,
      le.valuenum,
      le.valueuom,
      le.flag
    FROM `physionet-data.mimiciv_3_1_hosp.labevents` le
    LEFT JOIN `physionet-data.mimiciv_3_1_hosp.d_labitems` d
      ON le.itemid = d.itemid
    WHERE le.subject_id = {subject_id}
      AND le.hadm_id = {hadm_id}
      {time_filter}
      AND le.flag IS NOT NULL  -- Only abnormal results
    ORDER BY le.charttime DESC
    LIMIT {limit}
    """
    return get_client().query(query).to_dataframe()


def get_omr_in_time_bounds(subject_id, start_time=None, end_time=None, limit=500):
    """Get OMR records for a subject within a chartdate time range."""
    time_filter = ""
    if start_time and end_time:
        time_filter = f" AND chartdate BETWEEN DATE('{start_time}') AND DATE('{end_time}')"
    elif start_time:
        time_filter = f" AND chartdate >= DATE('{start_time}')"
    elif end_time:
        time_filter = f" AND chartdate <= DATE('{end_time}')"

    query = f"""
    SELECT
      subject_id,
      chartdate,
      seq_num,
      result_name,
      result_value
    FROM `physionet-data.mimiciv_3_1_hosp.omr`
    WHERE subject_id = {subject_id}
      {time_filter}
    ORDER BY chartdate DESC, seq_num DESC
    LIMIT {limit}
    """
    return get_client().query(query).to_dataframe()

def get_vital_signs(subject_id, hadm_id, start_time=None, end_time=None, limit=500):
    """Get vital signs from ICU stay for a patient, optionally within a time window."""
    time_filter = ""
    if start_time and end_time:
        time_filter = f" AND ce.charttime BETWEEN DATETIME('{start_time}') AND DATETIME('{end_time}')"
    elif start_time:
        time_filter = f" AND ce.charttime >= DATETIME('{start_time}')"
    elif end_time:
        time_filter = f" AND ce.charttime <= DATETIME('{end_time}')"

    query = f"""
    SELECT 
      ce.subject_id,
      ce.hadm_id,
      ce.charttime,
      d.label,
      ce.value,
      ce.valueuom
    FROM `physionet-data.mimiciv_3_1_icu.chartevents` ce
    LEFT JOIN `physionet-data.mimiciv_3_1_icu.d_items` d
      ON ce.itemid = d.itemid
    WHERE ce.subject_id = {subject_id} AND ce.hadm_id = {hadm_id}
      AND d.label IN ('Heart Rate', 'Blood Pressure systolic', 'Blood Pressure diastolic', 'Temperature F', 'Respiratory Rate', 'O2 Flow')
      {time_filter}
    ORDER BY ce.charttime DESC
    LIMIT {limit}
    """
    return get_client().query(query).to_dataframe()


def get_preliminary_admission_diagnosis(subject_id, hadm_id):
    """Get admission summary with diagnoses count and details."""
    query = f"""
    SELECT subject_id, hadm_id, di.icd_code, long_title as diagnosis_or_icd_description
        FROM `physionet-data.mimiciv_3_1_hosp.diagnoses_icd` di
        LEFT JOIN `physionet-data.mimiciv_3_1_hosp.d_icd_diagnoses` d
            ON di.icd_code = d.icd_code 
            AND di.icd_version = d.icd_version
        WHERE subject_id = {subject_id} AND hadm_id = {hadm_id}
    """
    return get_client().query(query).to_dataframe()


def get_transfer_summary(subject_id, hadm_id, start_time=None, end_time=None):
    """Get transfer summary for a patient admission."""
    time_filter = ""
    if start_time and end_time:
        time_filter = f" AND intime BETWEEN DATETIME('{start_time}') AND DATETIME('{end_time}')"
    elif start_time:
        time_filter = f" AND intime >= DATETIME('{start_time}')"
    elif end_time:
        time_filter = f" AND intime <= DATETIME('{end_time}')"

    query = f"""
    SELECT
        eventtype,
        careunit,
        intime,
        outtime
    FROM `physionet-data.mimiciv_3_1_hosp.transfers`
    WHERE subject_id = {subject_id} AND hadm_id = {hadm_id}
      {time_filter}
    ORDER BY intime ASC
    """
    return get_client().query(query).to_dataframe()


def get_medication_administration_data(
    subject_id,
    hadm_id,
    start_time=None,
    end_time=None,
    limit=500,
):
    """Get medication administration events for a patient admission."""
    time_filter = ""
    if start_time and end_time:
        time_filter = f" AND e.charttime BETWEEN DATETIME('{start_time}') AND DATETIME('{end_time}')"
    elif start_time:
        time_filter = f" AND e.charttime >= DATETIME('{start_time}')"
    elif end_time:
        time_filter = f" AND e.charttime <= DATETIME('{end_time}')"

    query = f"""
    SELECT
        e.subject_id,
        e.hadm_id,
        e.emar_id,
        e.charttime AS administration_time,
        e.scheduletime AS scheduled_time,
        e.medication,
        e.event_txt,
        d.emar_seq,
        d.administration_type,
        d.route,
        d.dose_due,
        d.dose_due_unit,
        d.dose_given,
        d.dose_given_unit,
        d.product_code,
        d.product_description
    FROM `physionet-data.mimiciv_3_1_hosp.emar` e
    LEFT JOIN `physionet-data.mimiciv_3_1_hosp.emar_detail` d
        ON e.emar_id = d.emar_id
    WHERE e.subject_id = {subject_id}
      AND e.hadm_id = {hadm_id}
      {time_filter}
      AND e.event_txt = 'Administered'  -- Only include administered medications
    ORDER BY e.charttime, d.emar_seq
    LIMIT {limit}
    """
    return get_client().query(query).to_dataframe()


def get_icu_stay_summary(subject_id, hadm_id, start_time=None, end_time=None):
    """Get ICU stay summary for a patient admission."""
    time_filter = ""
    if start_time and end_time:
        time_filter = f" AND intime BETWEEN DATETIME('{start_time}') AND DATETIME('{end_time}')"
    elif start_time:
        time_filter = f" AND intime >= DATETIME('{start_time}')"
    elif end_time:
        time_filter = f" AND intime <= DATETIME('{end_time}')"

    query = f"""
    SELECT
        stay_id,
        intime,
        outtime,
        los as lenght_of_stay
    FROM `physionet-data.mimiciv_3_1_icu.icustays`
    WHERE subject_id = {subject_id} AND hadm_id = {hadm_id}
      {time_filter}
    ORDER BY intime ASC
    """
    return get_client().query(query).to_dataframe()


def get_patient_events_in_icu(subject_id, hadm_id, stay_id, start_time=None, end_time=None, limit=500):
    """Get all events for a patient in ICU based on stay_id."""
    time_filter = ""
    if start_time and end_time:
        time_filter = f" AND ce.charttime BETWEEN DATETIME('{start_time}') AND DATETIME('{end_time}')"
    elif start_time:
        time_filter = f" AND ce.charttime >= DATETIME('{start_time}')"
    elif end_time:
        time_filter = f" AND ce.charttime <= DATETIME('{end_time}')"

    query = f"""
    SELECT
        ce.subject_id,
        ce.hadm_id,
        ce.stay_id,
        ce.charttime,
        d.label,
        ce.value,
        ce.valueuom
    FROM `physionet-data.mimiciv_3_1_icu.chartevents` ce
    LEFT JOIN `physionet-data.mimiciv_3_1_icu.d_items` d
      ON ce.itemid = d.itemid
        WHERE ce.subject_id = {subject_id}
            AND ce.hadm_id = {hadm_id}
            AND ce.stay_id = {stay_id}
      {time_filter}
    ORDER BY ce.charttime ASC
    LIMIT {limit}
    """
    return get_client().query(query).to_dataframe()


def get_patient_events_in_icu_filtered(subject_id, hadm_id, stay_id, start_time=None, end_time=None, irrelevant_labels=None, limit=500):
    """Get a filtered subset of ICU chart events to reduce noise."""
    if irrelevant_labels is None:
        irrelevant_labels = [
            'Safety Measures',
            'Height',
            'Height (cm)',
            'Education Topic'
        ]

    labels_sql = ", ".join([f"'{label}'" for label in irrelevant_labels])
    time_filter = ""
    if start_time and end_time:
        time_filter = f" AND ce.charttime BETWEEN DATETIME('{start_time}') AND DATETIME('{end_time}')"
    elif start_time:
        time_filter = f" AND ce.charttime >= DATETIME('{start_time}')"
    elif end_time:
        time_filter = f" AND ce.charttime <= DATETIME('{end_time}')"

    query = f"""
    SELECT
        ce.subject_id,
        ce.hadm_id,
        ce.stay_id,
        ce.charttime,
        d.label,
        ce.value,
        ce.valueuom
    FROM `physionet-data.mimiciv_3_1_icu.chartevents` ce
    LEFT JOIN `physionet-data.mimiciv_3_1_icu.d_items` d
      ON ce.itemid = d.itemid
        WHERE ce.subject_id = {subject_id}
            AND ce.hadm_id = {hadm_id}
            AND ce.stay_id = {stay_id}
      AND d.label NOT IN ({labels_sql})
      {time_filter}
    ORDER BY ce.charttime ASC
    LIMIT {limit}
    """
    return get_client().query(query).to_dataframe()


def get_datetimeevents(subject_id, hadm_id, stay_id, start_time=None, end_time=None, limit=200):
    """Get ICU datetime events for a stay."""
    time_filter = ""
    if start_time and end_time:
        time_filter = f" AND de.charttime BETWEEN DATETIME('{start_time}') AND DATETIME('{end_time}')"
    elif start_time:
        time_filter = f" AND de.charttime >= DATETIME('{start_time}')"
    elif end_time:
        time_filter = f" AND de.charttime <= DATETIME('{end_time}')"

    query = f"""
    SELECT
        de.subject_id,
        de.hadm_id,
        de.stay_id,
        de.charttime,
        d.label,
        de.value,
        de.valueuom
    FROM `physionet-data.mimiciv_3_1_icu.datetimeevents` de
    LEFT JOIN `physionet-data.mimiciv_3_1_icu.d_items` d
      ON de.itemid = d.itemid
        WHERE de.subject_id = {subject_id}
            AND de.hadm_id = {hadm_id}
            AND de.stay_id = {stay_id}
      {time_filter}
    ORDER BY de.charttime ASC
    LIMIT {limit}
    """
    return get_client().query(query).to_dataframe()


def get_ingredientevents(subject_id, hadm_id, stay_id, start_time=None, end_time=None, limit=200):
    """Get ICU ingredient events for a stay."""
    time_filter = ""
    if start_time and end_time:
        time_filter = f" AND ie.starttime BETWEEN DATETIME('{start_time}') AND DATETIME('{end_time}')"
    elif start_time:
        time_filter = f" AND ie.starttime >= DATETIME('{start_time}')"
    elif end_time:
        time_filter = f" AND ie.starttime <= DATETIME('{end_time}')"

    query = f"""
    SELECT
        ie.subject_id,
        ie.hadm_id,
        ie.stay_id,
        ie.starttime,
        ie.endtime,
        d.label,
        ie.amount,
        ie.amountuom,
        ie.rate,
        ie.rateuom
    FROM `physionet-data.mimiciv_3_1_icu.ingredientevents` ie
    LEFT JOIN `physionet-data.mimiciv_3_1_icu.d_items` d
      ON ie.itemid = d.itemid
        WHERE ie.subject_id = {subject_id}
            AND ie.hadm_id = {hadm_id}
            AND ie.stay_id = {stay_id}
      {time_filter}
    ORDER BY ie.starttime ASC
    LIMIT {limit}
    """
    return get_client().query(query).to_dataframe()


def get_inputevents(subject_id, hadm_id, stay_id, start_time=None, end_time=None, limit=200):
    """Get ICU input events for a stay."""
    time_filter = ""
    if start_time and end_time:
        time_filter = f" AND ie.starttime BETWEEN DATETIME('{start_time}') AND DATETIME('{end_time}')"
    elif start_time:
        time_filter = f" AND ie.starttime >= DATETIME('{start_time}')"
    elif end_time:
        time_filter = f" AND ie.starttime <= DATETIME('{end_time}')"

    query = f"""
    SELECT
        ie.subject_id,
        ie.hadm_id,
        ie.stay_id,
        ie.starttime,
        ie.endtime,
        d.label,
        ie.amount,
        ie.amountuom,
        ie.totalamount,
        ie.totalamountuom,
        ie.rate,
        ie.rateuom
    FROM `physionet-data.mimiciv_3_1_icu.inputevents` ie
    LEFT JOIN `physionet-data.mimiciv_3_1_icu.d_items` d
      ON ie.itemid = d.itemid
        WHERE ie.subject_id = {subject_id}
            AND ie.hadm_id = {hadm_id}
            AND ie.stay_id = {stay_id}
      {time_filter}
    ORDER BY ie.starttime ASC
    LIMIT {limit}
    """
    return get_client().query(query).to_dataframe()


def get_outputevents(subject_id, hadm_id, stay_id, start_time=None, end_time=None, limit=200):
    """Get ICU output events for a stay."""
    time_filter = ""
    if start_time and end_time:
        time_filter = f" AND oe.charttime BETWEEN DATETIME('{start_time}') AND DATETIME('{end_time}')"
    elif start_time:
        time_filter = f" AND oe.charttime >= DATETIME('{start_time}')"
    elif end_time:
        time_filter = f" AND oe.charttime <= DATETIME('{end_time}')"

    query = f"""
    SELECT
        oe.subject_id,
        oe.hadm_id,
        oe.stay_id,
        oe.charttime,
        d.label,
        oe.value,
        oe.valueuom
    FROM `physionet-data.mimiciv_3_1_icu.outputevents` oe
    LEFT JOIN `physionet-data.mimiciv_3_1_icu.d_items` d
      ON oe.itemid = d.itemid
        WHERE oe.subject_id = {subject_id}
            AND oe.hadm_id = {hadm_id}
            AND oe.stay_id = {stay_id}
      {time_filter}
    ORDER BY oe.charttime ASC
    LIMIT {limit}
    """
    return get_client().query(query).to_dataframe()


def get_procedureevents(subject_id, hadm_id, stay_id, start_time=None, end_time=None, limit=200):
    """Get ICU procedure events for a stay."""
    time_filter = ""
    if start_time and end_time:
        time_filter = f" AND pe.starttime BETWEEN DATETIME('{start_time}') AND DATETIME('{end_time}')"
    elif start_time:
        time_filter = f" AND pe.starttime >= DATETIME('{start_time}')"
    elif end_time:
        time_filter = f" AND pe.starttime <= DATETIME('{end_time}')"

    query = f"""
    SELECT
        pe.subject_id,
        pe.hadm_id,
        pe.stay_id,
        pe.starttime,
        pe.endtime,
        d.label,
        pe.value,
        pe.valueuom,
        pe.location,
        pe.locationcategory,
        pe.orderid
    FROM `physionet-data.mimiciv_3_1_icu.procedureevents` pe
    LEFT JOIN `physionet-data.mimiciv_3_1_icu.d_items` d
      ON pe.itemid = d.itemid
        WHERE pe.subject_id = {subject_id}
            AND pe.hadm_id = {hadm_id}
            AND pe.stay_id = {stay_id}
      {time_filter}
    ORDER BY pe.starttime ASC
    LIMIT {limit}
    """
    return get_client().query(query).to_dataframe()


def get_end_to_end_hospital_stay_data(subject_id, hadm_id):
    """Get all relevant data for a patient's hospital stay from admission to discharge."""
    admission_summary = get_preliminary_admission_diagnosis(subject_id, hadm_id)
    transfer_summary = get_transfer_summary(subject_id, hadm_id)
    procedures = get_procedures_with_descriptions(subject_id, hadm_id)
    prescribed_medications = get_prescribed_medication(subject_id, hadm_id)
    medication_administration = get_medication_administration_data(subject_id, hadm_id)
    icu_stay_summary = get_icu_stay_summary(subject_id, hadm_id)

    return {
        "admission_summary": admission_summary,
        "transfer_summary": transfer_summary,
        "procedures": procedures,
        "prescribed_medications": prescribed_medications,
        "medication_administration": medication_administration,
        "icu_stay_summary": icu_stay_summary
    }

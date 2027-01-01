from datetime import datetime, timedelta, timezone
import json
import unittest

from pydantic import ValidationError

from mimic_mcp.benchmark.contracts import (
    CaseScope, DiagnosisLabel, Prediction, RunSpec, normalize_icd,
)


def scope(**updates):
    return CaseScope(
        **{
            "case_id": "pilot:1:10:6", "cohort_version": "pilot",
            "subject_id": 1, "hadm_id": 10,
            "admittime": datetime(2150, 1, 1),
            "cutoff_hours": 6, "cutoff_time": datetime(2150, 1, 1, 6),
            **updates,
        }
    )


def prediction_json(**updates):
    return json.dumps({
        "subject_id": 1, "hadm_id": 10, "cutoff_hours": 6,
        "top_diagnoses": [{
            "icd_version": 10, "icd_code": "E119",
            "category": "E11", "broad_group": "endocrine", "confidence": 0.8,
        }],
        "abstain": False, "abstain_reason": None,
        "evidence": [{
            "resource": "labs", "timestamp": "2150-01-01T05:00:00",
            "tool_source": "benchmark_labs", "reference": "labevent:123",
        }],
        "differential": [], "missing_information": [], "final_rationale": "Test rationale",
        **updates,
    })


class ContractTests(unittest.TestCase):
    def test_ed_resources_and_proxy_evidence_respect_frozen_bounds(self):
        encounter = scope(evidence_start_time=scope().admittime - timedelta(hours=2))
        for resource, instant, valid in (
            ("ed_triage", encounter.evidence_start_time, True),
            ("ed_triage", encounter.admittime, True),
            ("ed_triage", encounter.admittime + timedelta(seconds=1), False),
            ("ed_vitals", encounter.cutoff_time, True),
            ("ed_vitals", encounter.evidence_start_time - timedelta(seconds=1), False),
        ):
            answer = Prediction.model_validate_json(prediction_json(evidence=[{
                "resource": resource, "timestamp": instant.isoformat(),
                "tool_source": "get_patient_" + resource,
                "reference": "Synthetic ED stay; explicit availability proxy",
            }]))
            if valid:
                answer.check_scope(encounter)
                with self.assertRaises(ValueError):
                    answer.check_scope(encounter.model_copy(update={"allowed_resources": ("labs",)}))
            else:
                with self.subTest(resource=resource, instant=instant), self.assertRaises(ValueError):
                    answer.check_scope(encounter)

    def test_history_lookback_preserves_legacy_identity_and_limits_prediction_evidence(self):
        self.assertNotIn("history_lookback_days", scope().model_dump(mode="json"))
        historical = scope(history_lookback_days=60, evidence_start_time=datetime(2149, 12, 31, 23))
        oldest = historical.admittime - timedelta(days=60)
        for days in (0, -1, True, "60", 10**10):
            with self.subTest(days=days), self.assertRaises(ValidationError):
                scope(history_lookback_days=days)
        with self.assertRaisesRegex(ValidationError, "history resource"):
            scope(history_lookback_days=60, allowed_resources=("labs",))
        for instant, valid in (
            (oldest, True), (oldest - timedelta(seconds=1), False),
            (historical.evidence_start_time - timedelta(seconds=1), True),
            (historical.evidence_start_time, False), (historical.admittime, False),
        ):
            answer = Prediction.model_validate_json(prediction_json(evidence=[{
                "resource": "history", "timestamp": instant.isoformat(),
                "tool_source": "get_patient_admission_history",
                "reference": "Synthetic prior admission, source_hadm_id=20; discharge availability proxy",
            }]))
            if valid:
                answer.check_scope(historical)
            else:
                with self.subTest(instant=instant), self.assertRaises(ValueError):
                    answer.check_scope(historical)

    def test_radiology_evidence_requires_the_resource_and_pre_cutoff_timestamp(self):
        raw = json.loads(prediction_json())
        raw["evidence"][0].update({
            "resource": "radiology", "tool_source": "get_patient_radiology_reports",
            "reference": "Synthetic note with preserved source times",
        })
        answer = Prediction.model_validate_json(json.dumps(raw))
        answer.check_scope(scope())
        with self.assertRaisesRegex(ValueError, "outside"):
            answer.check_scope(scope(allowed_resources=("labs",)))
        raw["evidence"][0]["timestamp"] = "2150-01-01T07:00:00"
        with self.assertRaisesRegex(ValueError, "outside"):
            Prediction.model_validate_json(json.dumps(raw)).check_scope(scope())

    def test_optional_target_coding_scheme_preserves_legacy_scopes_and_checks_predictions(self):
        legacy = scope()
        self.assertNotIn("target_icd_version", legacy.model_dump())
        self.assertEqual(CaseScope.model_validate_json(legacy.model_dump_json()), legacy)
        answer = Prediction.model_validate_json(prediction_json())
        answer.check_scope(legacy)
        answer.check_scope(scope(target_icd_version=10))
        with self.assertRaisesRegex(ValueError, "coding scheme"):
            answer.check_scope(scope(target_icd_version=9))
        uncoded = answer.model_copy(update={"top_diagnoses": (
            answer.top_diagnoses[0].model_copy(update={"icd_version": None, "icd_code": None}),
        )})
        uncoded.check_scope(scope(target_icd_version=9))

    def test_encounter_start_preserves_admission_anchor_and_rejects_old_contracts(self):
        start = scope().admittime - timedelta(hours=2)
        encounter = scope(evidence_start_time=start)
        self.assertEqual(encounter.cutoff_time, encounter.admittime + timedelta(hours=6))
        self.assertEqual(CaseScope.model_validate_json(encounter.model_dump_json()), encounter)
        self.assertEqual(scope().evidence_start_time, scope().admittime)
        for updates in (
            {"contract_version": "mimic-diagnosis-v1"},
            {"admittime": None},
            {"evidence_start_time": scope().admittime + timedelta(seconds=1)},
            {"evidence_start_time": start.replace(tzinfo=timezone.utc)},
        ):
            with self.subTest(updates=updates), self.assertRaises(ValidationError):
                scope(**updates)

    def test_prediction_can_cite_ed_evidence_but_not_an_earlier_encounter(self):
        encounter = scope(evidence_start_time=scope().admittime - timedelta(hours=2))
        raw = json.loads(prediction_json())
        raw["evidence"][0]["timestamp"] = encounter.evidence_start_time.isoformat()
        prediction = Prediction.model_validate_json(json.dumps(raw))
        prediction.check_scope(encounter)
        for timestamp in (
            encounter.evidence_start_time - timedelta(seconds=1),
            encounter.cutoff_time + timedelta(seconds=1),
        ):
            with self.subTest(timestamp=timestamp), self.assertRaises(ValueError):
                prediction.model_copy(update={"evidence": (
                    prediction.evidence[0].model_copy(update={"timestamp": timestamp}),
                )}).check_scope(encounter)

    def test_scope_rejects_arbitrary_cutoffs_extra_fields_and_coerced_identity(self):
        for updates in (
            {"cutoff_time": datetime(2150, 1, 2)},
            {"subject_id": "1"}, {"hadm_id": True},
            {"diagnosis": "hidden"}, {"allowed_resources": ("labs", "labs")},
            {"allowed_resources": ()}, {"allowed_resources": ("unknown_resource",)},
            {"admittime": datetime.fromisoformat("2150-01-01T00:00:00+00:00")},
        ):
            with self.subTest(updates=updates), self.assertRaises(ValidationError):
                scope(**updates)

    def test_icd_normalization_preserves_version_and_leading_zeroes(self):
        self.assertEqual(normalize_icd(" 001.0 ", 9), "0010")
        self.assertEqual(normalize_icd(" e11.9 ", 10), "E119")
        for code, version in (("", 10), ("E11 9", 10), ("E119", 11), ("病", 10)):
            with self.assertRaises(ValueError):
                normalize_icd(code, version)

    def test_label_rejects_unnormalized_codes(self):
        with self.assertRaises(ValidationError):
            DiagnosisLabel(icd_version=10, icd_code="e11.9", category="E11", broad_group="endocrine")

    def test_label_preserves_optional_description_and_rejects_blank_text(self):
        raw = {
            "icd_version": 10, "icd_code": "E119",
            "diagnosis_description": "Type 2 diabetes mellitus without complications",
            "category": "ICD10:E11", "broad_group": "ICD10:endocrine_nutritional_metabolic",
        }
        label = DiagnosisLabel.model_validate_json(json.dumps(raw))
        self.assertEqual(
            label.diagnosis_description, raw["diagnosis_description"],
        )
        self.assertEqual(
            DiagnosisLabel.model_validate_json(label.model_dump_json()), label,
        )
        for description in ("", "  ", 123):
            with self.subTest(description=description), self.assertRaises(ValidationError):
                DiagnosisLabel(**{
                    **raw, "diagnosis_description": description,
                })
        legacy = dict(raw)
        del legacy["diagnosis_description"]
        self.assertIsNone(DiagnosisLabel(**legacy).diagnosis_description)

    def test_prediction_json_round_trip_and_scope_validation(self):
        prediction = Prediction.model_validate_json(prediction_json())
        prediction.check_scope(scope())
        self.assertEqual(Prediction.model_validate_json(prediction.model_dump_json()), prediction)
        with self.assertRaisesRegex(ValueError, "identity"):
            prediction.check_scope(scope(hadm_id=11))

    def test_prediction_requires_strict_json_and_valid_abstention(self):
        for updates in (
            {"abstain": "false"}, {"top_diagnoses": []},
            {"abstain": True, "abstain_reason": None},
            {"abstain": True, "abstain_reason": "  "},
            {"unexpected": "field"},
            {"top_diagnoses": [{
                "icd_version": 10, "icd_code": "E119", "category": "E11",
                "broad_group": "endocrine", "confidence": "0.8",
            }]},
        ):
            with self.subTest(updates=updates), self.assertRaises(ValidationError):
                Prediction.model_validate_json(prediction_json(**updates))
        prediction = Prediction.model_validate_json(prediction_json(
            abstain=True, abstain_reason="Insufficient evidence", top_diagnoses=[],
        ))
        self.assertTrue(prediction.abstain)

    def test_prediction_rejects_future_or_wrong_resource_evidence(self):
        prediction = Prediction.model_validate_json(prediction_json())
        for evidence in (
            prediction.evidence[0].model_copy(update={"timestamp": scope().cutoff_time + timedelta(seconds=1)}),
            prediction.evidence[0].model_copy(update={"resource": "history", "timestamp": scope().admittime}),
        ):
            with self.assertRaises(ValueError):
                prediction.model_copy(update={"evidence": (evidence,)}).check_scope(scope())
        with self.assertRaises(ValueError):
            prediction.check_scope(scope(allowed_resources=("vitals",)))

    def test_best_effort_answer_can_be_low_confidence_without_an_unsupported_icd_code(self):
        raw = json.loads(prediction_json())
        raw["top_diagnoses"][0].update({
            "icd_version": None, "icd_code": None, "confidence": 0.15,
        })
        raw["final_rationale"] = "A working diagnosis is plausible, but its exact ICD code is uncertain."
        raw["missing_information"] = ["Confirmatory tests are unavailable."]
        prediction = Prediction.model_validate_json(json.dumps(raw))
        prediction.check_scope(scope())
        self.assertFalse(prediction.abstain)
        self.assertIsNone(prediction.abstain_reason)
        self.assertIsNone(prediction.top_diagnoses[0].icd_code)
        self.assertEqual(prediction.top_diagnoses[0].confidence, 0.15)

    def test_diagnosis_ranking_confidence_bounds_and_icd_pairs(self):
        diagnoses = json.loads(prediction_json())["top_diagnoses"]
        for updates in (
            {"confidence": 1.1}, {"confidence": -0.1},
            {"confidence": float("nan")}, {"icd_code": "e11.9"},
            {"icd_version": None},
        ):
            with self.subTest(updates=updates), self.assertRaises(ValidationError):
                Prediction.model_validate_json(prediction_json(
                    top_diagnoses=[{**diagnoses[0], **updates}],
                ))
        with self.assertRaisesRegex(ValidationError, "ranked"):
            Prediction.model_validate_json(prediction_json(top_diagnoses=[
                {**diagnoses[0], "confidence": 0.2}, diagnoses[0],
            ]))
        no_code = {**diagnoses[0], "icd_code": None, "icd_version": None}
        self.assertIsNone(Prediction.model_validate_json(
            prediction_json(top_diagnoses=[no_code]),
        ).top_diagnoses[0].icd_code)

    def test_run_spec_rejects_unpinned_models_and_extra_formatting_retries(self):
        raw = {
            "run_id": "run1", "cohort_version": "pilot", "mapping_version": "v1",
            "split_seed": "split1", "order_seed": "order1", "provider": "local",
            "model": "test-model", "model_revision": "revision-sha",
            "model_settings": {"temperature": 0.0}, "timeout_seconds": 120.0,
            "tool_version": "v1", "prompt_version": "v1",
        }
        self.assertEqual(RunSpec(**raw).formatting_retries, 1)
        for updates in ({"model": "auto"}, {"model_revision": "latest"}, {"formatting_retries": 2}):
            with self.assertRaises(ValidationError):
                RunSpec(**{**raw, **updates})

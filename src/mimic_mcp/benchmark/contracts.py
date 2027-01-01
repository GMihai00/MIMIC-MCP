"""Versioned contracts shared by cohort construction, tools, and runners."""

import math
from datetime import datetime, timedelta
from typing import Annotated, Literal, Self

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StrictFloat, StrictInt, model_validator


CONTRACT_VERSION = "mimic-diagnosis-v2"
EVIDENCE_POLICY_VERSION = "clinical-context-availability-v7"
Resource = Literal[
    "admission", "history", "labs", "microbiology", "vitals", "transfers", "radiology",
    "icu_assessments", "urine_output", "ed_triage", "ed_vitals", "procedures", "medications",
]
RESOURCES: tuple[Resource, ...] = (
    "admission", "history", "labs", "microbiology", "vitals", "transfers", "radiology",
    "icu_assessments", "urine_output", "ed_triage", "ed_vitals", "procedures", "medications",
)
PositiveId = Annotated[int, Field(strict=True, gt=0)]


def validate_cutoff_hours(value: int | float) -> float:
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError("cutoff_hours must be a finite, nonnegative number")
    try:
        timedelta(hours=value)
    except OverflowError as exc:
        raise ValueError("cutoff_hours exceeds the supported duration range") from exc
    return value


# StrictInt | StrictFloat accepts JSON integers and fractions but rejects booleans and strings.
CutoffHours = Annotated[StrictInt | StrictFloat, AfterValidator(validate_cutoff_hours)]
NonEmpty = Annotated[str, Field(min_length=1, pattern=r"\S")]
AttemptStatus = Literal["ok", "error", "invalid_prediction", "protocol_error", "tool_error"]


class Contract(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, allow_inf_nan=False, strict=True
    )


class CaseScope(Contract):
    contract_version: Literal["mimic-diagnosis-v2"] = CONTRACT_VERSION
    subject_id: PositiveId
    hadm_id: PositiveId
    admittime: datetime
    evidence_start_time: datetime = Field(
        default_factory=lambda data: data.get("admittime"), validate_default=True,
    )
    cutoff_hours: CutoffHours | None = None
    cutoff_time: datetime | None = None
    allowed_resources: tuple[Resource, ...] = RESOURCES
    target_icd_version: Literal[9, 10] | None = Field(
        default=None, exclude_if=lambda value: value is None,
    )
    history_lookback_days: Annotated[int, Field(strict=True, gt=0)] | None = Field(
        default=None, exclude_if=lambda value: value is None,
    )

    @model_validator(mode="after")
    def validate_scope(self) -> Self:
        if any(value is not None and value.tzinfo is not None for value in (
            self.admittime, self.evidence_start_time, self.cutoff_time,
        )):
            raise ValueError("MIMIC timestamps must be timezone-naive")
        if self.evidence_start_time > self.admittime:
            raise ValueError("evidence_start_time must not follow admission")
        try:
            expected_cutoff = (
                None if self.cutoff_hours is None else self.admittime + timedelta(hours=self.cutoff_hours)
            )
        except OverflowError as exc:
            raise ValueError("cutoff_time exceeds the timestamp range") from exc
        if self.cutoff_time != expected_cutoff:
            raise ValueError("cutoff_time must equal admittime plus cutoff_hours")
        if not self.allowed_resources or len(set(self.allowed_resources)) != len(self.allowed_resources):
            raise ValueError("allowed_resources must be non-empty and unique")
        if self.history_lookback_days is not None:
            if "history" not in self.allowed_resources:
                raise ValueError("History lookback requires the history resource")
            try:
                self.admittime - timedelta(days=self.history_lookback_days)
            except OverflowError as exc:
                raise ValueError("History lookback exceeds the timestamp range") from exc
        return self


def normalize_icd(code: str, version: int) -> str:
    if version not in (9, 10):
        raise ValueError("ICD version must be 9 or 10")
    normalized = code.strip().upper().replace(".", "")
    if not normalized or not normalized.isascii() or not normalized.isalnum():
        raise ValueError(f"Invalid ICD code: {code!r}")
    return normalized


class DiagnosisLabel(Contract):
    icd_version: Literal[9, 10]
    icd_code: NonEmpty
    diagnosis_description: NonEmpty | None = None
    category: NonEmpty
    broad_group: NonEmpty

    @model_validator(mode="after")
    def validate_code(self) -> Self:
        if self.icd_code != normalize_icd(self.icd_code, self.icd_version):
            raise ValueError("ICD code must be normalized (uppercase, no dots)")
        return self


class ManifestRow(Contract):
    scope: CaseScope
    split: Literal["development", "validation", "test"]
    label: DiagnosisLabel
    icu: bool
    eligible: bool
    exclusion_reasons: tuple[str, ...]

    @model_validator(mode="after")
    def validate_eligibility(self) -> Self:
        if self.eligible == bool(self.exclusion_reasons):
            raise ValueError("Eligibility must agree with exclusion reasons")
        if self.scope.target_icd_version not in (None, self.label.icd_version):
            raise ValueError("Case coding scheme must match the private label's ICD version")
        return self


class RankedDiagnosis(Contract):
    icd_version: Literal[9, 10] | None
    icd_code: NonEmpty | None
    category: NonEmpty
    broad_group: NonEmpty
    confidence: Annotated[float, Field(ge=0, le=1)]

    @model_validator(mode="after")
    def validate_icd_pair(self) -> Self:
        if (self.icd_code is None) != (self.icd_version is None):
            raise ValueError("Provide both ICD version and code, or neither")
        if self.icd_code is not None and self.icd_version is not None:
            if self.icd_code != normalize_icd(self.icd_code, self.icd_version):
                raise ValueError("Prediction ICD code must be normalized")
        return self


class Evidence(Contract):
    resource: Resource
    timestamp: datetime
    tool_source: NonEmpty
    reference: NonEmpty


class Differential(Contract):
    diagnosis: NonEmpty
    evidence_for: tuple[str, ...]
    evidence_against: tuple[str, ...]


class Prediction(Contract):
    model_config = ConfigDict(
        extra="forbid", frozen=True, allow_inf_nan=False, strict=True
    )
    subject_id: PositiveId
    hadm_id: PositiveId
    cutoff_hours: CutoffHours
    top_diagnoses: tuple[RankedDiagnosis, ...]
    abstain: bool
    abstain_reason: str | None
    evidence: tuple[Evidence, ...]
    differential: tuple[Differential, ...]
    missing_information: tuple[str, ...]
    final_rationale: NonEmpty

    @model_validator(mode="after")
    def validate_answer(self) -> Self:
        if self.abstain and not (self.abstain_reason and self.abstain_reason.strip()):
            raise ValueError("Abstentions require a reason")
        if not self.abstain and (not self.top_diagnoses or self.abstain_reason is not None):
            raise ValueError("Non-abstentions require diagnoses and no abstain_reason")
        confidences = [diagnosis.confidence for diagnosis in self.top_diagnoses]
        if confidences != sorted(confidences, reverse=True):
            raise ValueError("Diagnoses must be ranked by descending confidence")
        return self

    def check_scope(self, scope: CaseScope) -> None:
        if (self.subject_id, self.hadm_id, self.cutoff_hours) != (
            scope.subject_id, scope.hadm_id, scope.cutoff_hours
        ):
            raise ValueError("Prediction identity does not match case scope")
        if scope.target_icd_version is not None and any(
            diagnosis.icd_version not in (None, scope.target_icd_version)
            for diagnosis in self.top_diagnoses
        ):
            raise ValueError("Prediction ICD version does not match the requested coding scheme")
        for evidence in self.evidence:
            if (
                evidence.resource not in scope.allowed_resources
                or evidence.timestamp.tzinfo is not None
                or (scope.cutoff_time is not None and evidence.timestamp > scope.cutoff_time)
            ):
                raise ValueError("Prediction evidence is outside the case scope")
            if evidence.resource == "history":
                if evidence.timestamp >= scope.admittime:
                    raise ValueError("History evidence must precede admission")
                if scope.history_lookback_days is not None and not (
                    scope.admittime - timedelta(days=scope.history_lookback_days)
                    <= evidence.timestamp < scope.evidence_start_time
                ):
                    raise ValueError("History evidence is outside the configured lookback or overlaps the encounter")
            elif evidence.timestamp < scope.evidence_start_time:
                raise ValueError("Current-encounter evidence precedes evidence_start_time")
            elif evidence.resource == "ed_triage" and evidence.timestamp > scope.admittime:
                raise ValueError("ED triage uses an arrival-time proxy no later than admission")


class Usage(Contract):
    input_tokens: Annotated[int, Field(strict=True, ge=0)]
    output_tokens: Annotated[int, Field(strict=True, ge=0)]
    model_calls: Annotated[int, Field(strict=True, ge=0)]
    tool_calls: Annotated[int, Field(strict=True, ge=0)]
    cost: Annotated[float, Field(ge=0)] | None

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class ToolTrace(Contract):
    subject_id: PositiveId
    hadm_id: PositiveId
    cutoff_hours: CutoffHours | None
    tool_source: NonEmpty
    resource: Resource
    started_at: datetime
    elapsed_seconds: Annotated[float, Field(ge=0)]
    returned_rows: Annotated[int, Field(strict=True, ge=0)]
    status: Literal["ok", "no_data", "error"]
    error: str | None


class AttemptResult(Contract):
    contract_version: Literal["mimic-experiment-result-v1"] = "mimic-experiment-result-v1"
    run_key: NonEmpty
    attempt: PositiveId
    case_concurrency: PositiveId = 1
    scope: CaseScope
    setup_id: NonEmpty
    config_sha256: NonEmpty
    provider: Literal["ghcopilot", "ollama"]
    model: NonEmpty
    status: AttemptStatus
    started_at: datetime
    finished_at: datetime
    latency_seconds: Annotated[float, Field(ge=0)]
    inference_latency_seconds: Annotated[float, Field(ge=0)] | None
    response: str | None
    prediction: Prediction | None
    usage: dict[str, object]
    agent_calls: dict[str, int]
    tool_traces: tuple[ToolTrace, ...]
    error: str | None


class RunSpec(Contract):
    contract_version: Literal["mimic-diagnosis-v2"] = CONTRACT_VERSION
    run_id: NonEmpty
    cohort_version: NonEmpty
    mapping_version: NonEmpty
    split_seed: NonEmpty
    order_seed: NonEmpty
    provider: NonEmpty
    model: NonEmpty
    model_revision: NonEmpty
    model_settings: dict[str, str | int | float | bool | None]
    timeout_seconds: Annotated[float, Field(gt=0)]
    formatting_retries: Literal[1] = 1
    tool_version: NonEmpty
    prompt_version: NonEmpty

    @model_validator(mode="after")
    def validate_model(self) -> Self:
        if (
            self.model.strip().lower() in ("auto", "latest")
            or self.model_revision.strip().lower() in ("auto", "latest")
        ):
            raise ValueError("Benchmark runs require an explicitly pinned model revision")
        return self

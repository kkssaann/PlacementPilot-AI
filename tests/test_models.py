from placementpilot.models import JobRequirements, StudentProfile


def test_strict_groq_schemas():
    for cls in (JobRequirements, StudentProfile):
        schema = cls.model_json_schema()
        assert schema["additionalProperties"] is False
        assert set(schema["properties"]) == set(schema["required"])

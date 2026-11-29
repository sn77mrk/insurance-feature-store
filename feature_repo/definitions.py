"""Feature definitions: what the feature store knows about a customer, and when."""
from datetime import timedelta

from feast import Entity, FeatureService, FeatureView, Field, FileSource
from feast.types import Float64, Int64

customer = Entity(name="customer", join_keys=["customer_id"], description="Policyholder")

profile_source = FileSource(path="data/customer_profile.parquet", timestamp_field="event_timestamp")
activity_source = FileSource(path="data/customer_activity.parquet", timestamp_field="event_timestamp")

# Slowly changing attributes, refreshed a few times a year.
customer_profile = FeatureView(
    name="customer_profile",
    entities=[customer],
    ttl=timedelta(days=400),
    schema=[Field(name="age", dtype=Int64), Field(name="region_risk", dtype=Float64),
            Field(name="vehicle_age", dtype=Int64), Field(name="bonus_malus", dtype=Int64)],
    source=profile_source,
)

# Monthly behaviour snapshots.
customer_activity = FeatureView(
    name="customer_activity",
    entities=[customer],
    ttl=timedelta(days=45),
    schema=[Field(name="claims_12m", dtype=Int64), Field(name="km_12m", dtype=Float64)],
    source=activity_source,
)

claim_frequency_v1 = FeatureService(name="claim_frequency_v1", features=[customer_profile, customer_activity])

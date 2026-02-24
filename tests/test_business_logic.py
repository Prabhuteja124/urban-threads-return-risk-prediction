import pandas as pd
from src.models.evaluate_models import build_business_impact_table
from src.models.business_fixes import get_optimized_business_params


def test_business_impact_uses_false_positives_for_lost_sales():
    threshold_df=pd.DataFrame([{
    "threshold":0.5,
    "accuracy":0.8,
    "precision":0.7,
    "recall":0.9,
    "f1":0.79,
    "tn":20,
    "fp":5,
    "fn":2,
    "tp":10
    }])
    out=build_business_impact_table(
        threshold_df=threshold_df,
        total_orders=None,
        prevention_rate=1.0,
        lost_sale_rate=0.1,
        cost_per_return=100.0,
        intervention_cost=10.0,
        avg_order_value=1000.0
    ).iloc[0]

    expected_lost_sales=5*0.1*1000.0
    expected_intervention=(10+5)*10.0
    expected_logistics=10*1.0*100.0
    expected_net=expected_logistics-expected_intervention-expected_lost_sales

    assert abs(float(out["lost_sales"])-expected_lost_sales)<1e-9
    assert abs(float(out["intervention_cost"])-expected_intervention)<1e-9
    assert abs(float(out["logistics_saved"])-expected_logistics)<1e-9
    assert abs(float(out["net_savings"])-expected_net)<1e-9


def test_get_optimized_business_params_returns_consistent_values():
    threshold_df=pd.DataFrame([
    {"threshold":0.4,"f1":0.82,"tp":32,"fp":10,"fn":4,"tn":20},
    {"threshold":0.5,"f1":0.79,"tp":28,"fp":8,"fn":8,"tn":22}
    ])
    params=get_optimized_business_params(threshold_df=threshold_df,threshold=0.4)
    assert params["break_even_lost_sale_rate"]>=0.0
    assert 0.01<=params["lost_sale_rate"]<=0.05
    assert params["fp_tp_ratio"]>0.0


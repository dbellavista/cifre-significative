import zipfile

from cifresignificative.core.sources.opencoesione import dated_project_payments


def test_dated_payments_keep_net_reversals_and_audit_missing_dates(tmp_path):
    path = tmp_path / "payments.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("pagamenti.csv", (
            "COD_LOCALE_PROGETTO;OC_DATA_PAGAMENTI;TOT_PAGAMENTI\n"
            "keep;20210104;240,00\n"
            "keep;20210204;-20,00\n"
            "keep;;5,00\n"
            "keep;20230110;25,00\n"
            "omit;20210104;600,00\n"
        ))
    result = dated_project_payments(path, {"keep"}).set_index("year")
    assert result.payments_eur.to_dict() == {2021: 220.0, 0: 5.0, 2023: 25.0}
    assert dated_project_payments(path, {"absent"}).empty

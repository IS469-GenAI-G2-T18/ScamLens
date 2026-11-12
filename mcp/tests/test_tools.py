"""Tests run fully offline: replay mode reads tests/fixtures/snapshot.json, and the
live-mode tests swap the network for a fake transport."""
import asyncio
from pathlib import Path

import httpx
import pytest

from scamlens_tools import link_checker, lookups, site_setup
from scamlens_tools.email_checker import check_email
from scamlens_tools.link_checker import check_links, extract_urls
from scamlens_tools.sender_checker import check_sender

FIXTURE = Path(__file__).parent / "fixtures" / "snapshot.json"
DBS_SMS = ("DBS: Your account is locked. Verify within 24h at bit.ly/dbs-sg-verify "
           "or call +65 8123 4567")


@pytest.fixture(autouse=True)
def replay(monkeypatch):
    monkeypatch.setenv("SCAMLENS_LOOKUP_MODE", "replay")
    monkeypatch.setenv("SCAMLENS_SNAPSHOT", str(FIXTURE))
    monkeypatch.delenv("GOOGLE_SAFE_BROWSING_KEY", raising=False)
    monkeypatch.delenv("URLHAUS_AUTH_KEY", raising=False)
    monkeypatch.delenv("SCAMLENS_BLOCKLISTS", raising=False)
    lookups.reset_cache()
    yield
    lookups.reset_cache()


# ---- link checker -------------------------------------------------------------

def test_extracts_bare_and_full_links_but_not_abbreviations():
    text = "Go to bit.ly/abc or https://www.dbs.com.sg/x, e.g. today at 9 a.m. Thanks."
    assert extract_urls(text) == ["bit.ly/abc", "https://www.dbs.com.sg/x"]


def test_dbs_scam_link_is_expanded_and_flagged():
    result = check_links(DBS_SMS)
    link = result["links"][0]
    assert link["final_url"] == "https://dbs-sg-secure.top/login"
    assert link["domain_age_days"] == 3          # measured from the recording date
    assert link["imitates_brand"] == "DBS"
    assert link["risk"] == "high"
    assert result["overall_risk"] == "high"


def test_official_domain_is_low_risk():
    link = check_links("https://www.dbs.com.sg/personal")["links"][0]
    assert link["official_brand"] == "DBS" and link["risk"] == "low"


def test_government_subdomains_are_official():
    assert check_links("https://www.mom.gov.sg")["links"][0]["official_brand"] == "Singapore Government"


@pytest.mark.parametrize("url,brand", [
    ("https://paypa1.com/login", "PayPal"),          # digit swap
    ("https://xn--pple-43d.com", "Apple"),           # Cyrillic 'а' via punycode
    ("https://singpas.com/verify", "Singpass"),      # one letter missing
    ("https://dbs.com.sg.secure-login.xyz", "DBS"),  # brand in an unofficial domain
])
def test_lookalikes(url, brand):
    assert check_links(url)["links"][0]["imitates_brand"] == brand


def test_unknown_age_is_reported_as_unknown_not_safe():
    link = check_links("https://example-unlisted-site.com")["links"][0]
    assert link["domain_age_days"] is None and link["risk"] == "unknown"


def test_old_unrelated_domain_is_low():
    assert check_links("https://singtel.com")["links"][0]["risk"] == "low"


def test_live_mode_follows_redirect_headers_only(monkeypatch):
    monkeypatch.setenv("SCAMLENS_LOOKUP_MODE", "live")

    def handler(request):
        if request.url.host == "bit.ly":
            assert request.method == "HEAD"
            return httpx.Response(301, headers={"location": "https://evil.example.top/a"})
        if request.url.host == "crt.sh":
            return httpx.Response(200, json=[{"not_before": "2001-02-03T00:00:00"}])
        if request.url.host == "rdap.org":
            return httpx.Response(200, json={"events": [
                {"eventAction": "registration", "eventDate": "2000-01-01T00:00:00Z"}]})
        return httpx.Response(200)

    monkeypatch.setattr(site_setup.dns.resolver, "resolve", lambda *a, **kw: ["mx"])
    transport = httpx.MockTransport(handler)
    real_client = httpx.Client
    monkeypatch.setattr(link_checker.httpx, "Client", lambda **kw: real_client(transport=transport, **kw))
    monkeypatch.setattr(link_checker.httpx, "get",
                        lambda url, **kw: real_client(transport=transport).get(url, **kw))
    link = check_links("bit.ly/zzz")["links"][0]
    assert link["redirect_chain"] == ["http://bit.ly/zzz", "https://evil.example.top/a"]
    assert link["registered_on"] == "2000-01-01"
    assert link["has_mail_server"] is True
    assert link["first_certificate_on"] == "2001-02-03"
    assert link["blocklists"]["urlhaus"] == "not checked"  # no key set


def test_redirects_within_one_site_are_not_a_warning(monkeypatch):
    chains = {"amazon.sg": ["http://amazon.sg", "https://amazon.sg/", "https://www.amazon.sg/"],
              "bit.ly/x": ["http://bit.ly/x", "https://track.example-ads.com/r", "https://evil.example.top/a"]}
    monkeypatch.setattr(link_checker, "expand_redirects",
                        lambda url: chains[url.split("://", 1)[-1]])
    assert not any("redirect" in f for f in link_checker.check_url("amazon.sg")["flags"])
    assert "redirects through 2 different sites before arriving" in link_checker.check_url("bit.ly/x")["flags"]


def test_network_failure_becomes_unknown(monkeypatch):
    monkeypatch.setenv("SCAMLENS_LOOKUP_MODE", "live")

    def boom(*a, **kw):
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(link_checker.httpx, "Client", boom)
    monkeypatch.setattr(link_checker.httpx, "get", boom)
    monkeypatch.setattr(site_setup.httpx, "get", boom)
    monkeypatch.setattr(site_setup.dns.resolver, "resolve", boom)
    link = check_links("bit.ly/zzz")["links"][0]
    assert link["redirect_chain"] == ["http://bit.ly/zzz"]
    assert link["domain_age_days"] is None


def test_dbs_scam_site_setup_signals():
    link = check_links(DBS_SMS)["links"][0]
    assert link["has_mail_server"] is False
    assert any("certificate issued only 2 days ago" in f for f in link["flags"])


def test_blocklist_hit_makes_an_old_domain_high_risk():
    link = check_links("http://old-but-reported.com/x")["links"][0]
    assert link["blocklists"]["google_safe_browsing"] == "listed: social_engineering"
    assert link["risk"] == "high"


def test_blocklist_modes_for_the_comparison_experiment(monkeypatch):
    monkeypatch.setenv("SCAMLENS_BLOCKLISTS", "only")
    # blocklists alone miss the brand-new DBS scam site...
    assert check_links(DBS_SMS)["links"][0]["risk"] == "unknown"
    monkeypatch.setenv("SCAMLENS_BLOCKLISTS", "off")
    # ...which our own checks catch
    assert check_links(DBS_SMS)["links"][0]["risk"] == "high"
    assert check_links("http://old-but-reported.com/x")["links"][0]["risk"] == "low"


def test_quiet_old_site_is_low():
    assert check_links("https://quiet-old-shop.com")["links"][0]["risk"] == "low"


# ---- sender checker -----------------------------------------------------------

def test_mobile_number_claiming_to_be_bank_is_high_risk():
    r = check_sender("+65 8123 4567", "DBS")
    assert r["number_type"] == "mobile" and r["risk"] == "high"
    assert r["official_contacts_for_claimed_org"]  # gives the real numbers for the advice


def test_official_hotline_is_low_risk():
    assert check_sender("1800 111 1111", "DBS")["risk"] == "low"


def test_overseas_number_is_flagged():
    r = check_sender("+44 20 7946 0958", "UOB")
    assert r["country"] == "GB" and r["risk"] == "high"


def test_sender_ids():
    assert check_sender("DBS")["risk"] == "low"
    assert check_sender("DBS-Alert", "DBS")["risk"] == "medium"


def test_directions_in_the_message_are_not_a_sender():
    # The agent once checked "OCBC website > Contact us" from a genuine alert and got a false "not OCBC" flag.
    from scamlens_tools import contract
    for phrase in ("OCBC website > Contact us", "Call our Personal Banking hotline"):
        r = contract.sender(phrase, "sms", "OCBC")
        assert r["ok"] is False and "not a sender" in r["error"]
    assert contract.sender("OCBC", "sms", "OCBC")["risk"] == "low"
    assert contract.sender("Ninja Van", "sms")["ok"] is True           # two-word sender names still work
    assert contract.sender("ClinicReminder", "sms")["ok"] is True      # long single-word names too
    assert contract.sender("+65 8123 4567", "sms", "DBS")["ok"] is True


def test_sender_id_not_on_our_list_is_a_gap_not_a_warning():
    r = check_sender("Bright Smile")
    assert r["risk"] == "unknown" and not r["flags"] and r["could_not_check"]


def test_sender_id_imitating_a_known_name_is_flagged():
    r = check_sender("SG-Post", "SingPost")
    assert r["risk"] == "medium" and "SingPost" in r["flags"][0]


def test_likely_scam_label_is_high_risk():
    assert check_sender("Likely-SCAM", "DBS")["risk"] == "high"


def test_claimed_org_given_as_sender_name_or_domain():
    r = check_sender("gov.sg", "gov.sg")
    assert r["risk"] == "low" and not r["flags"]


def test_sender_id_match_ignores_spaces():
    assert check_sender("Ninja Van", "Ninja Van")["risk"] == "low"


# Genuine side: a contact missing from our short list is a gap, not a warning sign.

def test_sg_hotline_not_on_our_list_is_a_gap_not_a_warning():
    for number, org in (("1800 747 7000", "Standard Chartered"), ("+65 6325 9220", "Maybank")):
        r = check_sender(number, org)
        assert r["risk"] == "unknown" and not r["flags"] and org in r["could_not_check"][0]


def test_reference_numbers_and_codes_are_not_phone_numbers():
    for value in ("4501928736", "552810"):
        r = check_sender(value, "SingPost")
        assert r["risk"] == "unknown" and r["valid"] is False and "not a valid phone number" in r["flags"][0]


def test_another_name_of_a_brand_is_not_an_imitation():
    r = check_sender("POSB", "DBS")
    assert r["risk"] == "unknown" and not r["flags"]


def test_gov_sg_fits_any_government_body():
    for org in ("Ministry of Health", "MOH", "Singapore Customs", "SPF"):
        assert check_sender("gov.sg", org)["risk"] == "low", org


def test_scamshield_line_fits_a_police_message():
    assert check_sender("1799", "SPF")["risk"] == "low"
    assert check_sender("1799", "Singapore Police Force")["risk"] == "low"


# Scam side: these must stay suspicious.

def test_mobile_or_overseas_number_claiming_an_org_stays_high():
    assert check_sender("+65 8123 4567", "DBS")["risk"] == "high"
    assert check_sender("+65 8901 2345", "DBS")["risk"] == "high"
    assert check_sender("+44 20 7946 0958", "SPF")["risk"] == "high"
    # A made-up overseas number is still a number the scammer wants called.
    r = check_sender("+44 7700 900123", "SPF")
    assert r["risk"] == "high" and r["valid"] is False


def test_imitations_of_real_sender_names_stay_medium():
    for name, org in (("gov-sg", "MOH"), ("SG-GOV", "MOH"), ("DBS-Alert", "DBS"), ("SG-DBS", "DBS"),
                      ("SG-Post", "SingPost")):
        r = check_sender(name, org)
        assert r["risk"] == "medium" and "looks like" in r["flags"][0], name


def test_another_organisations_number_stays_medium():
    # Grouping is narrow: CPF and IRAS are both government, but a CPF number does not fit an IRAS message.
    r = check_sender("1800 227 1188", "IRAS")
    assert r["risk"] == "medium" and "CPF" in r["flags"][0]
    assert check_sender("1799", "DBS")["risk"] == "medium"
    assert check_sender("Singpass", "DBS")["risk"] == "medium"


def test_is_government():
    from scamlens_tools.reference import is_government
    assert all(map(is_government, ("Singapore Government", "SPF", "CPF", "Ministry of Manpower", "Singapore Customs")))
    assert not any(map(is_government, ("DBS", "SingPost", "Grab", None)))


def test_restricted_sg_domains_are_official():
    from scamlens_tools.reference import official_owner_of_domain
    assert official_owner_of_domain("smu.edu.sg") == "Singapore education institution"
    assert official_owner_of_domain("mom.gov.sg") == "Singapore Government"
    assert official_owner_of_domain("smu-edu.sg") is None


# ---- email checker ------------------------------------------------------------

PHISH = """Authentication-Results: mx.google.com; spf=fail smtp.mailfrom=dbs-alerts.top; dkim=none; dmarc=fail
From: "DBS Bank Security" <security@dbs-alerts.top>
Reply-To: help.dbs.sg@gmail.com
Subject: Your DBS account is suspended

body"""

GENUINE = """Authentication-Results: mx.google.com; spf=pass smtp.mailfrom=dbs.com; dkim=pass header.d=dbs.com; dmarc=pass
From: DBS <ibanking.alert@dbs.com>
Subject: Transaction alert

body"""


def test_spoofed_bank_email_is_high_risk():
    r = check_email(PHISH)
    assert r["risk"] == "high"
    assert r["authentication"]["dmarc"] == "fail"
    assert any("replies go to" in f for f in r["flags"])


def test_genuine_bank_email_is_low_risk():
    r = check_email(GENUINE)
    assert r["risk"] == "low" and r["flags"] == []


def test_brand_name_from_free_mail_is_high_risk():
    raw = "From: Singpass Support <singpass.help@gmail.com>\nSubject: hi\n\nx"
    r = check_email(raw)
    assert r["risk"] == "high" and "free email account" in r["flags"][0]


def test_redirect_from_an_unofficial_site_to_an_official_one_is_not_official(monkeypatch):
    # A scam domain can send our checker on to the real bank while showing the user its own page.
    monkeypatch.setattr(link_checker, "expand_redirects",
                        lambda url: [url, "https://www.dbs.com.sg/personal/default.page"])
    r = link_checker.check_url("http://dbs-unlock-sg.top/verify")
    assert r["official_brand"] is None and r["risk"] in ("medium", "high")
    assert any("only then redirects" in f for f in r["flags"])
    assert r["imitates_brand"] == "DBS"   # judged on where the link starts


def test_redirects_inside_one_organisation_stay_official(monkeypatch):
    for start, end in (("https://gov.sg/x", "https://www.gov.sg/x"), ("https://shopee.com", "https://shopee.sg/")):
        monkeypatch.setattr(link_checker, "expand_redirects", lambda url, end=end: [url, end])
        r = link_checker.check_url(start)
        assert r["official_brand"] is not None and r["risk"] == "low", (start, r["flags"])


def test_address_hidden_before_an_at_sign_is_high_risk(monkeypatch):
    monkeypatch.setattr(link_checker, "expand_redirects", lambda url: [url])
    from scamlens_tools import contract
    r = contract.link("https://dbs.com.sg@evil-site.co/login")
    assert r["domain"] == "evil-site.co" and r["is_official"] is False and r["risk"] == "high"
    assert any("hides its real address" in f for f in r["flags"])


def test_internal_addresses_are_never_fetched(monkeypatch):
    monkeypatch.setenv("SCAMLENS_LOOKUP_MODE", "live")

    def no_network(*a, **kw):
        raise AssertionError("tried to contact an internal address")
    monkeypatch.setattr(link_checker.httpx, "Client", no_network)
    for url in ("http://127.0.0.1/admin", "http://169.254.169.254/latest/meta-data", "http://localhost:8600/api",
                "http://192.168.1.1/"):
        assert link_checker.expand_redirects(url) == [url]
    assert link_checker.is_internal("10.0.0.5") and not link_checker.is_internal("dbs.com.sg")


def test_dmarc_pass_is_low_risk_only_for_an_official_domain():
    official = check_email("From: DBS <alerts@dbs.com.sg>\nAuthentication-Results: mx; spf=pass; dkim=pass; dmarc=pass\n\n")
    own = check_email("From: Deals <hi@cheap-deals-sg.com>\nAuthentication-Results: mx; spf=pass; dkim=pass; dmarc=pass\n\n")
    assert official["risk"] == "low" and own["risk"] == "unknown"

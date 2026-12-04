"""Feature groups for the ablation study.

The grouping is a judgment call based on the dataset documentation (UCI page and Prasad & Chandra, 2024),
which says CharContinuationRate, URLTitleMatchScore, URLCharProb and TLDLegitimateProb are derived from
other features. URLSimilarityIndex is the framework's key similarity feature. Justify or adjust this
grouping in the report.
"""

# Counted or computed directly from the URL string.
URL_LEXICAL = [
    "URLLength", "DomainLength", "IsDomainIP", "TLDLength", "NoOfSubDomain",
    "HasObfuscation", "NoOfObfuscatedChar", "ObfuscationRatio",
    "NoOfLettersInURL", "LetterRatioInURL", "NoOfDegitsInURL", "DegitRatioInURL",
    "NoOfEqualsInURL", "NoOfQMarkInURL", "NoOfAmpersandInURL",
    "NoOfOtherSpecialCharsInURL", "SpacialCharRatioInURL", "IsHTTPS",
]

# Derived from other features or from corpus statistics; suspected to carry most of the signal.
DERIVED = [
    "URLSimilarityIndex", "CharContinuationRate", "TLDLegitimateProb",
    "URLCharProb", "URLTitleMatchScore",
]

# Extracted from the downloaded web page (needs fetching the page, not just the URL).
PAGE_CONTENT = [
    "LineOfCode", "LargestLineLength", "HasTitle", "DomainTitleMatchScore",
    "HasFavicon", "Robots", "IsResponsive", "NoOfURLRedirect", "NoOfSelfRedirect",
    "HasDescription", "NoOfPopup", "NoOfiFrame", "HasExternalFormSubmit",
    "HasSocialNet", "HasSubmitButton", "HasHiddenFields", "HasPasswordField",
    "Bank", "Pay", "Crypto", "HasCopyrightInfo", "NoOfImage", "NoOfCSS", "NoOfJS",
    "NoOfSelfRef", "NoOfEmptyRef", "NoOfExternalRef",
]

ALL = URL_LEXICAL + DERIVED + PAGE_CONTENT

FEATURE_SETS = {
    "all": ALL,
    "no_similarity_index": [c for c in ALL if c != "URLSimilarityIndex"],
    "no_derived": URL_LEXICAL + PAGE_CONTENT,
    "url_lexical": URL_LEXICAL,
    "page_content": PAGE_CONTENT,
}

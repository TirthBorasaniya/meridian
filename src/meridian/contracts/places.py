"""Names of the places whose law can govern a contract."""

# ============= Names =============

US_STATE_LIST = [
    "Alabama", "Alaska", "Arizona", "Arkansas", "California", "Colorado", "Connecticut", "Delaware",
    "Florida", "Georgia", "Hawaii", "Idaho", "Illinois", "Indiana", "Iowa", "Kansas", "Kentucky",
    "Louisiana", "Maine", "Maryland", "Massachusetts", "Michigan", "Minnesota", "Mississippi",
    "Missouri", "Montana", "Nebraska", "Nevada", "New Hampshire", "New Jersey", "New Mexico",
    "New York", "North Carolina", "North Dakota", "Ohio", "Oklahoma", "Oregon", "Pennsylvania",
    "Rhode Island", "South Carolina", "South Dakota", "Tennessee", "Texas", "Utah", "Vermont",
    "Virginia", "Washington", "West Virginia", "Wisconsin", "Wyoming", "District of Columbia",
    "Puerto Rico",
]  # fmt: skip

# these call themselves a commonwealth and not a state
COMMONWEALTH_SET = {"Kentucky", "Massachusetts", "Pennsylvania", "Puerto Rico", "Virginia"}

CANADIAN_PROVINCE_LIST = [
    "Alberta", "British Columbia", "Manitoba", "New Brunswick", "Newfoundland and Labrador",
    "Nova Scotia", "Ontario", "Prince Edward Island", "Quebec", "Saskatchewan",
]  # fmt: skip

COUNTRY_LIST = [
    "Argentina", "Australia", "Austria", "Bahamas", "Bangladesh", "Barbados", "Belgium", "Bermuda",
    "Brazil", "British Virgin Islands", "Bulgaria", "Canada", "Cayman Islands", "Chile", "China",
    "Colombia", "Costa Rica", "Croatia", "Cyprus", "Czech Republic", "Denmark", "Egypt",
    "England and Wales", "Estonia", "Finland", "France", "Germany", "Gibraltar", "Greece",
    "Guernsey", "Hong Kong", "Hungary", "Iceland", "India", "Indonesia", "Ireland", "Isle of Man",
    "Israel", "Italy", "Jamaica", "Japan", "Jersey", "Kazakhstan", "Kenya", "Kuwait", "Latvia",
    "Liechtenstein", "Lithuania", "Luxembourg", "Macau", "Malaysia", "Malta", "Marshall Islands",
    "Mauritius", "Mexico", "Monaco", "Morocco", "Netherlands", "New Zealand", "Nigeria",
    "Northern Ireland", "Norway", "Pakistan", "Panama", "Peru", "Philippines", "Poland", "Portugal",
    "Qatar", "Romania", "Russia", "Saudi Arabia", "Scotland", "Serbia", "Singapore", "Slovakia",
    "Slovenia", "South Africa", "South Korea", "Spain", "Sweden", "Switzerland", "Taiwan",
    "Thailand", "Turkey", "Ukraine", "United Arab Emirates", "United Kingdom", "United States",
    "Uruguay", "Vietnam",
]  # fmt: skip

# other ways to write a place; a word such as "English" counts only in front of "law"
ALIAS_DICT = {
    "England & Wales": "England and Wales",
    "England": "England and Wales",
    "Wales": "England and Wales",
    "Great Britain": "United Kingdom",
    "Holland": "Netherlands",
    "Korea": "South Korea",
    "P.R.C.": "China",
    "PRC": "China",
    "Québec": "Quebec",
    "Russian Federation": "Russia",
    "Türkiye": "Turkey",
    "U.S.": "United States",
    "U.S.A.": "United States",
    "USA": "United States",
}
ADJECTIVE_DICT = {
    "Canadian": "Canada",
    "Chinese": "China",
    "Dutch": "Netherlands",
    "English": "England and Wales",
    "French": "France",
    "German": "Germany",
    "Irish": "Ireland",
    "Israeli": "Israel",
    "Italian": "Italy",
    "Japanese": "Japan",
    "Scottish": "Scotland",
    "Spanish": "Spain",
    "Swedish": "Sweden",
    "Swiss": "Switzerland",
}

# the law of a state or province comes with that of its country, which then says nothing new
PARENT_DICT = {
    **dict.fromkeys(US_STATE_LIST, "United States"),
    **dict.fromkeys(CANADIAN_PROVINCE_LIST, "Canada"),
    "Hong Kong": "China",
    "Macau": "China",
    "England and Wales": "United Kingdom",
    "Scotland": "United Kingdom",
    "Northern Ireland": "United Kingdom",
}
PLACE_SET = {*US_STATE_LIST, *CANADIAN_PROVINCE_LIST, *COUNTRY_LIST}
# names that a playbook can use for many places
GROUP_DICT = {
    "any US state": frozenset(US_STATE_LIST),
    "any Canadian province": frozenset(CANADIAN_PROVINCE_LIST),
}

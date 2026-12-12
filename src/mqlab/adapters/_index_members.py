"""The companies in the S&P 500 index at the end of 2015 and at the end of 2018. Data only, not an adapter.

Why a list from the past: testing a rule on the companies that are large TODAY tests it on the survivors, and the
survivors are the ones that went up. A list fixed before the sample starts holds the companies that were later
bought, renamed, shrunk or wiped out as well as the ones that grew. The 2018 list (sample from 2019) came first;
the 2015 list (sample from 2016, where Alpaca's history starts) replaced it as the research universe a day later.

Source: the row dated 2018-12-24 (the last change before the year end) of "S&P 500 Historical Components & Changes
(Updated).csv" in https://github.com/fja05680/sp500 (MIT licence), read 2026-12-04. That file is a private
compilation (a list published with Andreas Clenow's "Trading Evolved", kept up from Wikipedia's record of index
changes), not the index provider's own record. 505 tickers: the index held 500 companies, five with two share classes.
"""

MEMBERS_2018 = (
    "A", "AAL", "AAP", "AAPL", "ABBV", "ABC", "ABMD", "ABT", "ACN", "ADBE", "ADI", "ADM", "ADP", "ADS", "ADSK", "AEE", "AEP", "AES", "AFL", "AGN",
    "AIG", "AIV", "AIZ", "AJG", "AKAM", "ALB", "ALGN", "ALK", "ALL", "ALLE", "ALXN", "AMAT", "AMD", "AME", "AMG", "AMGN", "AMP", "AMT", "AMZN",
    "ANET", "ANSS", "ANTM", "AON", "AOS", "APA", "APC", "APD", "APH", "APTV", "ARE", "ARNC", "ATVI", "AVB", "AVGO", "AVY", "AWK", "AXP", "AZO", "BA",
    "BAC", "BAX", "BBT", "BBY", "BDX", "BEN", "BF.B", "BHF", "BHGE", "BIIB", "BK", "BKNG", "BLK", "BLL", "BMY", "BR", "BRK.B", "BSX", "BWA", "BXP",
    "C", "CAG", "CAH", "CAT", "CB", "CBOE", "CBRE", "CBS", "CCI", "CCL", "CDNS", "CE", "CELG", "CERN", "CF", "CFG", "CHD", "CHRW", "CHTR", "CI",
    "CINF", "CL", "CLX", "CMA", "CMCSA", "CME", "CMG", "CMI", "CMS", "CNC", "CNP", "COF", "COG", "COO", "COP", "COST", "COTY", "CPB", "CPRI", "CPRT",
    "CRM", "CSCO", "CSX", "CTAS", "CTL", "CTSH", "CTXS", "CVS", "CVX", "CXO", "D", "DAL", "DE", "DFS", "DG", "DGX", "DHI", "DHR", "DIS", "DISCA",
    "DISCK", "DISH", "DLR", "DLTR", "DOV", "DRE", "DRI", "DTE", "DUK", "DVA", "DVN", "DWDP", "DXC", "EA", "EBAY", "ECL", "ED", "EFX", "EIX", "EL",
    "EMN", "EMR", "EOG", "EQIX", "EQR", "ES", "ESS", "ETFC", "ETN", "ETR", "EVRG", "EW", "EXC", "EXPD", "EXPE", "EXR", "F", "FANG", "FAST", "FB",
    "FBHS", "FCX", "FDX", "FE", "FFIV", "FIS", "FISV", "FITB", "FL", "FLIR", "FLR", "FLS", "FLT", "FMC", "FOX", "FOXA", "FRT", "FTI", "FTNT", "FTV",
    "GD", "GE", "GILD", "GIS", "GLW", "GM", "GOOG", "GOOGL", "GPC", "GPN", "GPS", "GRMN", "GS", "GT", "GWW", "HAL", "HAS", "HBAN", "HBI", "HCA",
    "HCP", "HD", "HES", "HFC", "HIG", "HII", "HLT", "HOG", "HOLX", "HON", "HP", "HPE", "HPQ", "HRB", "HRL", "HRS", "HSIC", "HST", "HSY", "HUM", "IBM",
    "ICE", "IDXX", "IFF", "ILMN", "INCY", "INFO", "INTC", "INTU", "IP", "IPG", "IPGP", "IQV", "IR", "IRM", "ISRG", "IT", "ITW", "IVZ", "JBHT", "JCI",
    "JEC", "JEF", "JKHY", "JNJ", "JNPR", "JPM", "JWN", "K", "KEY", "KEYS", "KHC", "KIM", "KLAC", "KMB", "KMI", "KMX", "KO", "KR", "KSS", "KSU", "L",
    "LB", "LEG", "LEN", "LH", "LIN", "LKQ", "LLL", "LLY", "LMT", "LNC", "LNT", "LOW", "LRCX", "LUV", "LW", "LYB", "M", "MA", "MAA", "MAC", "MAR",
    "MAS", "MAT", "MCD", "MCHP", "MCK", "MCO", "MDLZ", "MDT", "MET", "MGM", "MHK", "MKC", "MLM", "MMC", "MMM", "MNST", "MO", "MOS", "MPC", "MRK",
    "MRO", "MS", "MSCI", "MSFT", "MSI", "MTB", "MTD", "MU", "MXIM", "MYL", "NBL", "NCLH", "NDAQ", "NEE", "NEM", "NFLX", "NFX", "NI", "NKE", "NKTR",
    "NLSN", "NOC", "NOV", "NRG", "NSC", "NTAP", "NTRS", "NUE", "NVDA", "NWL", "NWS", "NWSA", "O", "OKE", "OMC", "ORCL", "ORLY", "OXY", "PAYX", "PBCT",
    "PCAR", "PCG", "PEG", "PEP", "PFE", "PFG", "PG", "PGR", "PH", "PHM", "PKG", "PKI", "PLD", "PM", "PNC", "PNR", "PNW", "PPG", "PPL", "PRGO", "PRU",
    "PSA", "PSX", "PVH", "PWR", "PXD", "PYPL", "QCOM", "QRVO", "RCL", "RE", "REG", "REGN", "RF", "RHI", "RHT", "RJF", "RL", "RMD", "ROK", "ROL",
    "ROP", "ROST", "RSG", "RTN", "SBAC", "SBUX", "SCG", "SCHW", "SEE", "SHW", "SIVB", "SJM", "SLB", "SLG", "SNA", "SNPS", "SO", "SPG", "SPGI", "SRE",
    "STI", "STT", "STX", "STZ", "SWK", "SWKS", "SYF", "SYK", "SYMC", "SYY", "T", "TAP", "TDG", "TEL", "TGT", "TIF", "TJX", "TMK", "TMO", "TPR",
    "TRIP", "TROW", "TRV", "TSCO", "TSN", "TSS", "TTWO", "TWTR", "TXN", "TXT", "UA", "UAA", "UAL", "UDR", "UHS", "ULTA", "UNH", "UNM", "UNP", "UPS",
    "URI", "USB", "UTX", "V", "VAR", "VFC", "VIAB", "VLO", "VMC", "VNO", "VRSK", "VRSN", "VRTX", "VTR", "VZ", "WAT", "WBA", "WCG", "WDC", "WEC",
    "WELL", "WFC", "WHR", "WLTW", "WM", "WMB", "WMT", "WRK", "WU", "WY", "WYNN", "XEC", "XEL", "XLNX", "XOM", "XRAY", "XRX", "XYL", "YUM", "ZBH",
    "ZION", "ZTS",
)

# ---- derived from the data (written by a script; see docs/REPORT.md) ----

#: The companies in the index at the end of 2015 (the row dated 2015-12-31 of the same file, 502 tickers), each as a
#: dated Alpaca symbol whose history starts in the first week of 2016. Most are the file's ticker read as of the end of
#: 2015. The file names some companies by a ticker they took later (AABA for Yahoo, KDP for Dr Pepper Snapple): those
#: are read as of the first later year-end at which the ticker reaches back to January 2016. Four it names by a later
#: ticker that does not reach back are under the ticker they had in 2015: Delphi Automotive (DLPH, in the file as
#: APTV), Alcoa (AA, as ARNC), Baker Hughes (BHI, as BHGE) and Under Armour (UA, as UAA).
UNIVERSE_2015 = (
    "A@2015", "AA@2015", "AABA@2017", "AAL@2015", "AAP@2015", "AAPL@2015", "ABBV@2015", "ABC@2015", "ABT@2015", "ACN@2015", "ADBE@2015",
    "ADI@2015", "ADM@2015", "ADP@2015", "ADS@2015", "ADSK@2015", "ADT@2015", "AEE@2015", "AEP@2015", "AES@2015", "AET@2015", "AFL@2015",
    "AGN@2015", "AIG@2015", "AIV@2015", "AIZ@2015", "AKAM@2015", "ALL@2015", "ALLE@2015", "ALXN@2015", "AMAT@2015", "AME@2015", "AMG@2015",
    "AMGN@2015", "AMP@2015", "AMT@2015", "AMZN@2015", "AN@2015", "ANDV@2017", "ANTM@2015", "AON@2015", "APA@2015", "APC@2015", "APD@2015",
    "APH@2015", "ARG@2015", "ATVI@2015", "AVB@2015", "AVGO@2015", "AVY@2015", "AXP@2015", "AZO@2015", "BA@2015", "BAC@2015", "BAX@2015",
    "BBBY@2015", "BBT@2015", "BBY@2015", "BCR@2015", "BDX@2015", "BEN@2015", "BF.B@2015", "BHI@2015", "BIIB@2015", "BK@2015", "BKNG@2018",
    "BLK@2015", "BLL@2015", "BMY@2015", "BRCM@2015", "BRK.B@2015", "BSX@2015", "BWA@2015", "BXLT@2015", "BXP@2015", "C@2015", "CA@2015",
    "CAG@2015", "CAH@2015", "CAM@2015", "CAT@2015", "CB@2015", "CBRE@2018", "CBS@2015", "CCE@2015", "CCI@2015", "CCL@2015", "CELG@2015",
    "CERN@2015", "CF@2015", "CHD@2015", "CHK@2015", "CHRW@2015", "CI@2015", "CINF@2015", "CL@2015", "CLX@2015", "CMA@2015", "CMCSA@2015",
    "CME@2015", "CMG@2015", "CMI@2015", "CMS@2015", "CNP@2015", "CNX@2015", "COF@2015", "COG@2015", "COL@2015", "COP@2015", "COST@2015",
    "CPB@2015", "CPGX@2015", "CRM@2015", "CSCO@2015", "CSRA@2015", "CSX@2015", "CTAS@2015", "CTL@2015", "CTSH@2015", "CTXS@2015", "CVC@2015",
    "CVS@2015", "CVX@2015", "D@2015", "DAL@2015", "DD@2015", "DE@2015", "DFS@2015", "DG@2015", "DGX@2015", "DHI@2015", "DHR@2015",
    "DIS@2015", "DISCA@2015", "DISCK@2015", "DLPH@2015", "DLTR@2015", "DNB@2015", "DO@2015", "DOV@2015", "DOW@2015", "DRI@2015", "DTE@2015",
    "DUK@2015", "DVA@2015", "DVN@2015", "EA@2015", "EBAY@2015", "ECL@2015", "ED@2015", "EFX@2015", "EIX@2015", "EL@2015", "EMC@2015",
    "EMN@2015", "EMR@2015", "ENDP@2015", "EOG@2015", "EQIX@2015", "EQR@2015", "EQT@2015", "ES@2015", "ESRX@2015", "ESS@2015", "ESV@2015",
    "ETFC@2015", "ETN@2015", "ETR@2015", "EW@2015", "EXC@2015", "EXPD@2015", "EXPE@2015", "F@2015", "FAST@2015", "FB@2015", "FCX@2015",
    "FDX@2015", "FE@2015", "FFIV@2015", "FIS@2015", "FISV@2015", "FITB@2015", "FLIR@2015", "FLR@2015", "FLS@2015", "FMC@2015", "FOSL@2015",
    "FOX@2015", "FOXA@2015", "FSLR@2015", "FTI@2015", "FTR@2015", "GAS@2015", "GD@2015", "GE@2015", "GGP@2015", "GILD@2015", "GIS@2015",
    "GLW@2015", "GM@2015", "GMCR@2015", "GME@2015", "GOOG@2015", "GOOGL@2015", "GPC@2015", "GPS@2015", "GRMN@2015", "GS@2015", "GT@2015",
    "GWW@2015", "HAL@2015", "HAR@2015", "HAS@2015", "HBAN@2015", "HBI@2015", "HCA@2015", "HCP@2015", "HD@2015", "HES@2015", "HIG@2015",
    "HOG@2015", "HON@2015", "HOT@2015", "HP@2015", "HPE@2015", "HPQ@2015", "HRB@2015", "HRL@2015", "HRS@2015", "HSIC@2015", "HST@2015",
    "HSY@2015", "HUM@2015", "IBM@2015", "ICE@2015", "IFF@2015", "ILMN@2015", "INTC@2015", "INTU@2015", "IP@2015", "IPG@2015", "IR@2015",
    "IRM@2015", "ISRG@2015", "ITW@2015", "IVZ@2015", "JBHT@2015", "JCI@2015", "JEC@2015", "JEF@2018", "JNJ@2015", "JNPR@2015", "JPM@2015",
    "JWN@2015", "K@2015", "KDP@2018", "KEY@2015", "KHC@2015", "KIM@2015", "KLAC@2015", "KMB@2015", "KMI@2015", "KMX@2015", "KO@2015",
    "KORS@2015", "KR@2015", "KSS@2015", "KSU@2015", "L@2015", "LB@2015", "LEG@2015", "LEN@2015", "LH@2015", "LLL@2015", "LLTC@2015",
    "LLY@2015", "LM@2015", "LMT@2015", "LNC@2015", "LOW@2015", "LRCX@2015", "LUV@2015", "LVLT@2015", "LYB@2015", "M@2015", "MA@2015",
    "MAC@2015", "MAR@2015", "MAS@2015", "MAT@2015", "MCD@2015", "MCHP@2015", "MCK@2015", "MCO@2015", "MDLZ@2015", "MDT@2015", "MET@2015",
    "MHK@2015", "MJN@2015", "MKC@2015", "MLM@2015", "MMC@2015", "MMM@2015", "MNK@2015", "MNST@2015", "MO@2015", "MON@2015", "MOS@2015",
    "MPC@2015", "MRK@2015", "MRO@2015", "MS@2015", "MSFT@2015", "MSI@2015", "MTB@2015", "MU@2015", "MUR@2015", "MYL@2015", "NAVI@2015",
    "NBL@2015", "NDAQ@2015", "NEE@2015", "NEM@2015", "NFLX@2015", "NFX@2015", "NI@2015", "NKE@2015", "NLSN@2015", "NOC@2015", "NOV@2015",
    "NRG@2015", "NSC@2015", "NTAP@2015", "NTRS@2015", "NUE@2015", "NVDA@2015", "NWL@2015", "NWS@2015", "NWSA@2015", "O@2015", "OI@2015",
    "OKE@2015", "OMC@2015", "ORCL@2015", "ORLY@2015", "OXY@2015", "PAYX@2015", "PBCT@2015", "PBI@2015", "PCAR@2015", "PCG@2015", "PCL@2015",
    "PCP@2015", "PDCO@2015", "PEG@2015", "PEP@2015", "PFE@2015", "PFG@2015", "PG@2015", "PGR@2015", "PH@2015", "PHM@2015", "PKI@2015",
    "PLD@2015", "PM@2015", "PNC@2015", "PNR@2015", "PNW@2015", "POM@2015", "PPG@2015", "PPL@2015", "PRGO@2015", "PRU@2015", "PSA@2015",
    "PSX@2015", "PVH@2015", "PWR@2015", "PX@2015", "PXD@2015", "PYPL@2015", "QCOM@2015", "QRVO@2015", "R@2015", "RAI@2015", "RCL@2015",
    "REGN@2015", "RF@2015", "RHI@2015", "RHT@2015", "RIG@2015", "RL@2015", "ROK@2015", "ROP@2015", "ROST@2015", "RRC@2015", "RSG@2015",
    "RTN@2015", "SBUX@2015", "SCG@2015", "SCHW@2015", "SE@2015", "SEE@2015", "SHW@2015", "SIG@2015", "SJM@2015", "SLB@2015", "SLG@2015",
    "SNA@2015", "SNDK@2015", "SNI@2015", "SO@2015", "SPG@2015", "SPGI@2016", "SPLS@2015", "SRCL@2015", "SRE@2015", "STI@2015", "STJ@2015",
    "STT@2015", "STX@2015", "STZ@2015", "SWK@2015", "SWKS@2015", "SWN@2015", "SYF@2015", "SYK@2015", "SYMC@2015", "SYY@2015", "T@2015",
    "TAP@2015", "TDC@2015", "TE@2015", "TEL@2015", "TGNA@2015", "TGT@2015", "THC@2015", "TIF@2015", "TJX@2015", "TMK@2015", "TMO@2015",
    "TPR@2017", "TRIP@2015", "TROW@2015", "TRV@2015", "TSCO@2015", "TSN@2015", "TSS@2015", "TWC@2015", "TWX@2015", "TXN@2015", "TXT@2015",
    "UA@2015", "UAL@2015", "UHS@2015", "UNH@2015", "UNM@2015", "UNP@2015", "UPS@2015", "URBN@2015", "URI@2015", "USB@2015", "UTX@2015",
    "V@2015", "VAR@2015", "VFC@2015", "VIAB@2015", "VLO@2015", "VMC@2015", "VNO@2015", "VRSK@2015", "VRSN@2015", "VRTX@2015", "VTR@2015",
    "VZ@2015", "WAT@2015", "WBA@2015", "WDC@2015", "WEC@2015", "WELL@2018", "WFC@2015", "WFM@2015", "WHR@2015", "WM@2015", "WMB@2015",
    "WMT@2015", "WRK@2015", "WU@2015", "WY@2015", "WYND@2018", "WYNN@2015", "XEC@2015", "XEL@2015", "XL@2015", "XLNX@2015", "XOM@2015",
    "XRAY@2015", "XRX@2015", "XYL@2015", "YUM@2015", "ZBH@2015", "ZION@2015", "ZTS@2015",
)

#: The last daily bar Alpaca serves for each company whose history stops before the sample does (read 2026-12-05, sample
#: to 2026-10-30): it was bought, merged away, taken private or delisted. A position held on that day is paid out in
#: cash at that close. For a company that failed that is too kind to a holder and too harsh on a short seller: the
#: shares went on to be worth little or nothing. Silicon Valley Bank (last traded at $106.04), Frontier
#: Communications, Bed Bath & Beyond and Endo are in this table; Chesapeake, Diamond Offshore, Ensco/Valaris and
#: Mallinckrodt are in CUT for the same reason.
ENDED = {
    "ABMD@2018": "2022-12-21", "AGN@2018": "2020-05-08", "ALXN@2018": "2021-07-20", "ANSS@2018": "2025-07-16", "APC@2018": "2019-08-08", "ATVI@2018": "2023-10-13",
    "AVB@2018": "2026-08-14", "CBS@2018": "2025-08-06", "CELG@2018": "2019-11-20", "CERN@2018": "2022-06-07", "CMA@2018": "2026-01-30", "COG@2018": "2026-05-06",
    "CTXS@2018": "2022-09-29", "CXO@2018": "2021-01-15", "DFS@2018": "2025-05-16", "DISCA@2018": "2022-04-08", "DISCK@2018": "2022-04-08", "DISH@2018": "2023-12-29",
    "DRE@2018": "2022-09-30", "EA@2018": "2026-08-04", "ETFC@2018": "2020-10-01", "FL@2018": "2025-09-05", "FLIR@2018": "2021-05-13", "HBI@2018": "2025-11-28",
    "HES@2018": "2025-07-17", "HOLX@2018": "2026-04-06", "INFO@2018": "2022-02-25", "IPG@2018": "2025-11-26", "JNPR@2018": "2025-07-01", "JWN@2018": "2025-05-20",
    "K@2018": "2025-12-10", "KSU@2018": "2021-12-13", "LEG@2018": "2026-08-26", "LLL@2018": "2019-06-28", "MRO@2018": "2024-11-21", "MXIM@2018": "2021-08-25",
    "MYL@2018": "2020-11-16", "NBL@2018": "2020-10-02", "NFX@2018": "2019-02-12", "NLSN@2018": "2022-10-11", "PBCT@2018": "2022-04-01", "PXD@2018": "2024-05-02",
    "QRVO@2018": "2026-10-02", "RHT@2018": "2019-07-08", "RTN@2018": "2020-04-02", "SEE@2018": "2026-04-08", "SIVB@2018": "2023-03-09", "STI@2018": "2019-12-06",
    "TIF@2018": "2021-01-06", "TSS@2018": "2019-09-17", "TWTR@2018": "2022-10-27", "VAR@2018": "2021-04-14", "VIAB@2018": "2019-12-04", "WBA@2018": "2025-08-27",
    "WCG@2018": "2020-01-23", "XEC@2018": "2021-09-30", "XLNX@2018": "2022-02-11", "AABA@2017": "2019-10-02", "ADT@2015": "2016-04-29", "AET@2015": "2018-11-28",
    "AGN@2015": "2020-05-08", "ALXN@2015": "2021-07-20", "ANDV@2017": "2018-09-28", "APC@2015": "2019-08-08", "ARG@2015": "2016-05-20", "ATVI@2015": "2023-10-13",
    "AVB@2015": "2026-08-14", "BBBY@2015": "2023-05-02", "BCR@2015": "2017-12-28", "BHI@2015": "2017-07-03", "BRCM@2015": "2016-01-29", "BXLT@2015": "2016-06-02",
    "CA@2015": "2018-11-05", "CAM@2015": "2016-04-01", "CB@2015": "2016-01-14", "CBS@2015": "2025-08-06", "CELG@2015": "2019-11-20", "CERN@2015": "2022-06-07",
    "CMA@2015": "2026-01-30", "COG@2015": "2026-05-06", "COL@2015": "2018-11-26", "CPGX@2015": "2016-06-30", "CSRA@2015": "2018-04-03", "CTXS@2015": "2022-09-29",
    "CVC@2015": "2016-06-20", "DFS@2015": "2025-05-16", "DISCA@2015": "2022-04-08", "DISCK@2015": "2022-04-08", "DNB@2015": "2019-02-07", "EA@2015": "2026-08-04",
    "EMC@2015": "2016-09-06", "ENDP@2015": "2022-08-25", "ESRX@2015": "2018-12-20", "ETFC@2015": "2020-10-01", "FLIR@2015": "2021-05-13", "FTR@2015": "2020-04-23",
    "GAS@2015": "2016-06-30", "GGP@2015": "2018-08-27", "GMCR@2015": "2016-03-02", "HAR@2015": "2017-03-10", "HBI@2015": "2025-11-28", "HES@2015": "2025-07-17",
    "HOT@2015": "2016-09-22", "IPG@2015": "2025-11-26", "JCI@2015": "2016-09-02", "JNPR@2015": "2025-07-01", "JWN@2015": "2025-05-20", "K@2015": "2025-12-10",
    "KSU@2015": "2021-12-13", "LEG@2015": "2026-08-26", "LLL@2015": "2019-06-28", "LLTC@2015": "2017-03-10", "LM@2015": "2020-07-31", "LMT@2015": "2016-08-15",
    "LVLT@2015": "2017-10-12", "MJN@2015": "2017-06-14", "MON@2015": "2018-06-06", "MRO@2015": "2024-11-21", "MYL@2015": "2020-11-16", "NBL@2015": "2020-10-02",
    "NFX@2015": "2019-02-12", "NLSN@2015": "2022-10-11", "PBCT@2015": "2022-04-01", "PCL@2015": "2016-02-19", "PCP@2015": "2016-01-29", "PDCO@2015": "2025-04-17",
    "POM@2015": "2016-03-23", "PX@2015": "2018-10-30", "PXD@2015": "2024-05-02", "QRVO@2015": "2026-10-02", "RAI@2015": "2017-07-24", "RHT@2015": "2019-07-08",
    "RTN@2015": "2020-04-02", "SCG@2015": "2018-12-31", "SE@2015": "2017-02-24", "SEE@2015": "2026-04-08", "SNDK@2015": "2016-05-12", "SNI@2015": "2018-03-06",
    "SPLS@2015": "2017-09-12", "SRCL@2015": "2024-10-31", "STI@2015": "2019-12-06", "STJ@2015": "2017-01-04", "SWN@2015": "2024-09-30", "TE@2015": "2016-06-30",
    "TIF@2015": "2021-01-06", "TSS@2015": "2019-09-17", "TWC@2015": "2016-05-17", "TWX@2015": "2018-06-14", "VAR@2015": "2021-04-14", "VIAB@2015": "2019-12-04",
    "WBA@2015": "2025-08-27", "WFM@2015": "2017-08-25", "WMB@2015": "2016-06-28", "XEC@2015": "2021-09-30", "XL@2015": "2016-07-22", "XLNX@2015": "2022-02-11",
}

#: Companies whose series from Alpaca is wrong after a reorganisation, and the last day before it goes wrong. This
#: lab stops the series there, which treats the company as leaving the universe at a fair price that day. Found by
#: looking at every day on which the adjusted and unadjusted returns disagree, every one-day move above 40 %, every bar
#: with no volume, and every quiet one-day fall of 17 % or more; known spin-offs and splits were checked by date.
#: A smaller false move on a day with no recorded corporate action would not have been found.
CUT = {
    "DWDP@2018": "2019-05-31",      # DowDuPont's split into Dow, DuPont and Corteva: +149 % on 2019-06-03, the one-for-three share consolidation taken as a gain
    "FOX@2018": "2019-03-18",      # 21st Century Fox was bought by Disney and the new Fox Corporation took its tickers: -22 % on 2019-03-19 that no holder lost (found on 2026-12-05)
    "FOXA@2018": "2019-03-18",      # as FOX: -22 % on 2019-03-19
    "IR@2018": "2020-02-28",      # Ingersoll-Rand's split into Trane Technologies and the new Ingersoll Rand: -31 % on 2020-03-02 against -22 % unadjusted, neither a real return
    "ARNC@2018": "2020-03-31",      # Arconic's split into Howmet and Arconic Corp: the series follows the ticker to the smaller new company, -89 % on 2020-04-01
    "UTX@2018": "2020-04-02",      # United Technologies' merger with Raytheon and spin-off of Carrier and Otis: -71 % on 2020-04-03
    "MAC@2018": "2020-04-20",      # Macerich's dividend paid mostly in shares, taken as a split: +35 % on 2020-04-21 against -4 % unadjusted
    "AIV@2018": "2020-11-02",      # Aimco's special dividend, share consolidation and split into two companies: +51 % on 2020-11-03 against -16 % unadjusted
    "LB@2018": "2021-08-02",      # L Brands became Bath & Body Works: the series is not followed to the new ticker, repeats one price for three years, then becomes an unrelated company
    "UA@2015": "2016-04-07",      # Under Armour's issue of class C shares as a dividend: -49 % on 2016-04-08 that no holder lost
    "WRK@2015": "2016-05-13",      # WestRock's spin-off of Ingevity: -85 % on 2016-05-16 against -7 % unadjusted
    "AA@2015": "2016-10-31",      # Alcoa's split into Arconic and the new Alcoa: -73 % on 2016-11-01
    "XRX@2015": "2016-12-30",      # Xerox's spin-off of Conduent: +20 % on 2017-01-03 against -21 % unadjusted
    "TGNA@2015": "2017-05-31",      # Tegna's spin-off of Cars.com: -78 % on 2017-06-01
    "DD@2015": "2017-08-31",      # DuPont merged into DowDuPont: the series repeats one price from 2017-09-01
    "CNX@2015": "2017-11-28",      # Consol Energy's split into CNX Resources and a coal company: -90 % on 2017-11-29
    "DLPH@2015": "2017-12-04",      # Delphi Automotive became Aptiv and spun off Delphi Technologies, which took the ticker: -82 % on 2017-12-05
    "WYND@2018": "2018-05-31",      # Wyndham Worldwide's spin-off of Wyndham Hotels, not adjusted for: -55 % on 2018-06-01
    "EQT@2015": "2018-11-12",      # EQT's spin-off of Equitrans: -57 % on 2018-11-13 against -46 % unadjusted
    "FOX@2015": "2019-03-18",      # 21st Century Fox was bought by Disney and the new Fox Corporation took its tickers: -22 % on 2019-03-19 that no holder lost
    "FOXA@2015": "2019-03-18",      # as FOX: -22 % on 2019-03-19
    "DOW@2015": "2019-05-31",      # Dow Chemical became DowDuPont, whose split shows +149 % on 2019-06-03
    "IR@2015": "2020-02-28",      # as in the 2018 list
    "UTX@2015": "2020-04-02",      # as in the 2018 list
    "MAC@2015": "2020-04-20",      # as in the 2018 list
    "DO@2015": "2020-04-24",      # Diamond Offshore's bankruptcy: one price repeated from 2020-04-27, then the shares of the reorganised company
    "CHK@2015": "2020-06-26",      # Chesapeake's bankruptcy: one price repeated from 2020-06-29, then the shares of the reorganised company
    "ESV@2015": "2020-08-14",      # Ensco (by then Valaris) went bankrupt: one price repeated from 2020-08-17, then the shares of the reorganised company
    "MNK@2015": "2020-10-09",      # Mallinckrodt's bankruptcy: one price repeated from 2020-10-12, then the shares of the reorganised company
    "AIV@2015": "2020-11-02",      # as in the 2018 list
    "LB@2015": "2021-08-02",      # as in the 2018 list
}

#: Single daily bars that are plainly wrong and are left out (Nordstrom closed at 46.36, "64.13" and 47.37 on three
#: consecutive days in March 2018). The day has no price; the return is measured across it.
BAD_BARS = {
    "JWN@2015": ["2018-03-26"],
}

#: Half-spread of the national best bid and offer in basis points, MEASURED from Alpaca's consolidated quote history:
#: the 95th percentile (in effect the widest but one, interpolated) of six readings a company, each the median over the
#: minute from 15:30 New York, on six days spread across its last year of trading in the sample (for most, November
#: 2025 to October 2026). The afternoon, because a rule on daily bars trades at the close. The same minute at 10:00
#: was read too and is typically nearly three times as wide; it is not used here, and a rule that traded these
#: companies in the morning would be under-costed by this table. A company in both lists has one measurement.
MEASURED_HALF_SPREAD_BPS_DATED = {
    "A@2018": 5.48, "AAL@2018": 4.41, "AAP@2018": 8.94, "AAPL@2018": 0.38, "ABBV@2018": 2.19, "ABC@2018": 5.5, "ABMD@2018": 10.05,
    "ABT@2018": 1.75, "ACN@2018": 3.19, "ADBE@2018": 2.71, "ADI@2018": 4.56, "ADM@2018": 2.4, "ADP@2018": 3.19, "ADS@2018": 14.04,
    "ADSK@2018": 5.51, "AEE@2018": 2.18, "AEP@2018": 2.68, "AES@2018": 3.53, "AFL@2018": 1.52, "AGN@2018": 1.24, "AIG@2018": 1.29,
    "AIV@2018": 5.61, "AIZ@2018": 11.78, "AJG@2018": 9.0, "AKAM@2018": 4.63, "ALB@2018": 6.65, "ALGN@2018": 18.98, "ALK@2018": 3.62,
    "ALL@2018": 3.81, "ALLE@2018": 8.02, "ALXN@2018": 4.55, "AMAT@2018": 3.57, "AMD@2018": 2.32, "AME@2018": 5.59, "AMG@2018": 19.67,
    "AMGN@2018": 3.05, "AMP@2018": 5.88, "AMT@2018": 3.45, "AMZN@2018": 0.57, "ANET@2018": 4.4, "ANSS@2018": 7.14, "ANTM@2018": 4.51,
    "AON@2018": 2.51, "AOS@2018": 4.05, "APA@2018": 2.45, "APC@2018": 1.13, "APD@2018": 4.19, "APH@2018": 2.5, "APTV@2018": 3.55,
    "ARE@2018": 4.69, "ARNC@2018": 2.79, "ATVI@2018": 0.69, "AVB@2018": 4.9, "AVGO@2018": 1.71, "AVY@2018": 7.69, "AWK@2018": 3.92,
    "AXP@2018": 4.24, "AZO@2018": 10.03, "BA@2018": 3.44, "BAC@2018": 1.02, "BAX@2018": 2.76, "BBT@2018": 1.16, "BBY@2018": 2.45,
    "BDX@2018": 4.25, "BEN@2018": 2.2, "BF.B@2018": 3.44, "BHF@2018": 17.45, "BHGE@2018": 1.4, "BIIB@2018": 10.69, "BK@2018": 2.5,
    "BKNG@2018": 10.16, "BLK@2018": 6.26, "BLL@2018": 2.6, "BMY@2018": 1.09, "BR@2018": 6.62, "BRK.B@2018": 1.78, "BSX@2018": 1.37,
    "BWA@2018": 4.92, "BXP@2018": 3.73, "C@2018": 1.14, "CAG@2018": 3.65, "CAH@2018": 4.97, "CAT@2018": 3.66, "CB@2018": 2.78,
    "CBOE@2018": 6.97, "CBRE@2018": 6.02, "CBS@2018": 4.8, "CCI@2018": 2.02, "CCL@2018": 1.93, "CDNS@2018": 4.9, "CE@2018": 4.33,
    "CELG@2018": 0.71, "CERN@2018": 1.17, "CF@2018": 6.82, "CFG@2018": 1.55, "CHD@2018": 4.81, "CHRW@2018": 4.62, "CHTR@2018": 5.32,
    "CI@2018": 3.81, "CINF@2018": 4.26, "CL@2018": 1.65, "CLX@2018": 3.45, "CMA@2018": 7.31, "CMCSA@2018": 2.34, "CME@2018": 3.15,
    "CMG@2018": 1.62, "CMI@2018": 7.57, "CMS@2018": 1.38, "CNC@2018": 3.65, "CNP@2018": 1.3, "COF@2018": 2.03, "COG@2018": 2.15,
    "COO@2018": 3.36, "COP@2018": 1.55, "COST@2018": 3.07, "COTY@2018": 24.76, "CPB@2018": 2.58, "CPRI@2018": 3.26, "CPRT@2018": 1.84,
    "CRM@2018": 2.29, "CSCO@2018": 0.87, "CSX@2018": 1.36, "CTAS@2018": 9.7, "CTL@2018": 9.41, "CTSH@2018": 1.88, "CTXS@2018": 2.27,
    "CVS@2018": 1.96, "CVX@2018": 1.03, "CXO@2018": 2.31, "D@2018": 1.29, "DAL@2018": 2.22, "DE@2018": 4.76, "DFS@2018": 6.66,
    "DG@2018": 7.74, "DGX@2018": 7.15, "DHI@2018": 4.69, "DHR@2018": 3.62, "DIS@2018": 1.36, "DISCA@2018": 2.01, "DISCK@2018": 2.03,
    "DISH@2018": 9.85, "DLR@2018": 4.05, "DLTR@2018": 5.24, "DOV@2018": 5.7, "DRE@2018": 1.96, "DRI@2018": 7.32, "DTE@2018": 3.41,
    "DUK@2018": 1.2, "DVA@2018": 6.58, "DVN@2018": 1.52, "DWDP@2018": 1.54, "DXC@2018": 5.21, "EA@2018": 4.04, "EBAY@2018": 2.93,
    "ECL@2018": 4.64, "ED@2018": 2.7, "EFX@2018": 6.68, "EIX@2018": 3.06, "EL@2018": 6.58, "EMN@2018": 9.17, "EMR@2018": 3.65,
    "EOG@2018": 2.95, "EQIX@2018": 8.45, "EQR@2018": 1.65, "ES@2018": 2.15, "ESS@2018": 6.85, "ETFC@2018": 1.32, "ETN@2018": 2.93,
    "ETR@2018": 2.49, "EVRG@2018": 1.23, "EW@2018": 2.84, "EXC@2018": 1.18, "EXPD@2018": 3.86, "EXPE@2018": 6.09, "EXR@2018": 6.18,
    "F@2018": 4.18, "FANG@2018": 3.22, "FAST@2018": 1.2, "FB@2018": 1.24, "FBHS@2018": 3.25, "FCX@2018": 1.64, "FDX@2018": 5.13,
    "FE@2018": 1.11, "FFIV@2018": 4.52, "FIS@2018": 2.12, "FISV@2018": 2.01, "FITB@2018": 1.2, "FL@2018": 4.75, "FLIR@2018": 4.78,
    "FLR@2018": 4.18, "FLS@2018": 8.0, "FLT@2018": 8.9, "FMC@2018": 5.69, "FOX@2018": 3.75, "FOXA@2018": 2.19, "FRT@2018": 5.99,
    "FTI@2018": 3.63, "FTNT@2018": 2.38, "FTV@2018": 2.6, "GD@2018": 4.88, "GE@2018": 3.04, "GILD@2018": 2.78, "GIS@2018": 1.52,
    "GLW@2018": 3.98, "GM@2018": 1.29, "GOOG@2018": 0.97, "GOOGL@2018": 0.59, "GPC@2018": 4.31, "GPN@2018": 5.63, "GPS@2018": 2.44,
    "GRMN@2018": 8.13, "GS@2018": 3.15, "GT@2018": 10.58, "GWW@2018": 8.6, "HAL@2018": 2.13, "HAS@2018": 4.96, "HBAN@2018": 3.24,
    "HBI@2018": 10.68, "HCA@2018": 3.9, "HCP@2018": 3.07, "HD@2018": 1.74, "HES@2018": 4.34, "HFC@2018": 5.05, "HIG@2018": 2.39,
    "HII@2018": 8.74, "HLT@2018": 3.68, "HOG@2018": 5.1, "HOLX@2018": 5.48, "HON@2018": 4.55, "HP@2018": 4.34, "HPE@2018": 2.3,
    "HPQ@2018": 2.63, "HRB@2018": 4.53, "HRL@2018": 2.55, "HRS@2018": 4.07, "HSIC@2018": 5.48, "HST@2018": 2.98, "HSY@2018": 4.68,
    "HUM@2018": 14.51, "IBM@2018": 4.06, "ICE@2018": 2.4, "IDXX@2018": 8.36, "IFF@2018": 4.6, "ILMN@2018": 8.28, "INCY@2018": 7.58,
    "INFO@2018": 2.13, "INTC@2018": 1.36, "INTU@2018": 4.33, "IP@2018": 2.55, "IPG@2018": 4.04, "IPGP@2018": 93.99, "IQV@2018": 6.98,
    "IR@2018": 2.44, "IRM@2018": 6.37, "ISRG@2018": 3.9, "IT@2018": 7.14, "ITW@2018": 4.23, "IVZ@2018": 2.17, "JBHT@2018": 22.45,
    "JCI@2018": 3.4, "JEC@2018": 7.71, "JEF@2018": 6.46, "JKHY@2018": 4.1, "JNJ@2018": 1.41, "JNPR@2018": 1.45, "JPM@2018": 1.76,
    "JWN@2018": 2.34, "K@2018": 0.64, "KEY@2018": 2.85, "KEYS@2018": 4.73, "KHC@2018": 2.21, "KIM@2018": 2.41, "KLAC@2018": 5.88,
    "KMB@2018": 2.1, "KMI@2018": 1.83, "KMX@2018": 8.56, "KO@2018": 0.73, "KR@2018": 1.44, "KSS@2018": 4.0, "KSU@2018": 5.09,
    "L@2018": 4.17, "LB@2018": 2.53, "LEG@2018": 5.58, "LEN@2018": 3.92, "LH@2018": 7.12, "LIN@2018": 4.53, "LKQ@2018": 2.99,
    "LLL@2018": 2.94, "LLY@2018": 4.5, "LMT@2018": 3.76, "LNC@2018": 2.89, "LNT@2018": 1.5, "LOW@2018": 3.29, "LRCX@2018": 4.23,
    "LUV@2018": 1.43, "LW@2018": 4.43, "LYB@2018": 3.18, "M@2018": 2.85, "MA@2018": 2.23, "MAA@2018": 3.7, "MAC@2018": 6.49,
    "MAR@2018": 3.01, "MAS@2018": 3.37, "MAT@2018": 3.37, "MCD@2018": 1.91, "MCHP@2018": 2.23, "MCK@2018": 12.31, "MCO@2018": 4.61,
    "MDLZ@2018": 0.91, "MDT@2018": 1.16, "MET@2018": 1.86, "MGM@2018": 3.63, "MHK@2018": 10.18, "MKC@2018": 2.79, "MLM@2018": 7.15,
    "MMC@2018": 3.23, "MMM@2018": 2.53, "MNST@2018": 1.26, "MO@2018": 1.44, "MOS@2018": 2.56, "MPC@2018": 5.46, "MRK@2018": 1.61,
    "MRO@2018": 2.15, "MS@2018": 1.8, "MSCI@2018": 4.6, "MSFT@2018": 0.95, "MSI@2018": 5.26, "MTB@2018": 5.04, "MTD@2018": 23.54,
    "MU@2018": 2.53, "MXIM@2018": 1.54, "MYL@2018": 3.22, "NBL@2018": 5.64, "NCLH@2018": 3.22, "NDAQ@2018": 1.73, "NEE@2018": 1.12,
    "NEM@2018": 2.41, "NFLX@2018": 2.83, "NFX@2018": 3.26, "NI@2018": 1.93, "NKE@2018": 1.36, "NKTR@2018": 18.56, "NLSN@2018": 2.87,
    "NOC@2018": 5.79, "NOV@2018": 3.75, "NRG@2018": 6.96, "NSC@2018": 5.1, "NTAP@2018": 6.05, "NTRS@2018": 8.19, "NUE@2018": 4.98,
    "NVDA@2018": 0.49, "NWL@2018": 13.88, "NWS@2018": 1.79, "NWSA@2018": 2.03, "O@2018": 0.91, "OKE@2018": 2.05, "OMC@2018": 2.05,
    "ORCL@2018": 2.2, "ORLY@2018": 1.99, "OXY@2018": 1.23, "PAYX@2018": 2.12, "PBCT@2018": 3.01, "PCAR@2018": 3.12, "PCG@2018": 3.63,
    "PEG@2018": 2.25, "PEP@2018": 1.74, "PFE@2018": 2.03, "PFG@2018": 2.61, "PG@2018": 1.03, "PGR@2018": 4.41, "PH@2018": 5.8,
    "PHM@2018": 5.06, "PKG@2018": 8.03, "PKI@2018": 6.78, "PLD@2018": 2.85, "PM@2018": 3.13, "PNC@2018": 4.85, "PNR@2018": 3.6,
    "PNW@2018": 3.73, "PPG@2018": 3.79, "PPL@2018": 1.45, "PRGO@2018": 5.02, "PRU@2018": 2.51, "PSA@2018": 4.14, "PSX@2018": 3.72,
    "PVH@2018": 12.35, "PWR@2018": 6.92, "PXD@2018": 1.93, "PYPL@2018": 1.12, "QCOM@2018": 3.08, "QRVO@2018": 6.41, "RCL@2018": 4.21,
    "RE@2018": 8.97, "REG@2018": 3.75, "REGN@2018": 8.2, "RF@2018": 2.08, "RHI@2018": 8.51, "RHT@2018": 0.55, "RJF@2018": 5.6,
    "RL@2018": 9.02, "RMD@2018": 8.42, "ROK@2018": 6.79, "ROL@2018": 1.85, "ROP@2018": 6.71, "ROST@2018": 3.12, "RSG@2018": 4.3,
    "RTN@2018": 4.24, "SBAC@2018": 18.99, "SBUX@2018": 1.34, "SCHW@2018": 1.1, "SEE@2018": 7.82, "SHW@2018": 2.6, "SIVB@2018": 9.19,
    "SJM@2018": 4.43, "SLB@2018": 1.48, "SLG@2018": 6.71, "SNA@2018": 10.72, "SNPS@2018": 5.85, "SO@2018": 1.06, "SPG@2018": 3.81,
    "SPGI@2018": 3.55, "SRE@2018": 2.11, "STI@2018": 0.93, "STT@2018": 4.42, "STX@2018": 5.8, "STZ@2018": 4.57, "SWK@2018": 6.67,
    "SWKS@2018": 4.0, "SYF@2018": 2.98, "SYK@2018": 4.25, "SYMC@2018": 2.3, "SYY@2018": 1.83, "T@2018": 2.2, "TAP@2018": 3.29,
    "TDG@2018": 12.09, "TEL@2018": 5.37, "TGT@2018": 3.52, "TIF@2018": 7.78, "TJX@2018": 2.38, "TMK@2018": 8.95, "TMO@2018": 3.96,
    "TPR@2018": 4.0, "TRIP@2018": 5.59, "TROW@2018": 4.4, "TRV@2018": 5.7, "TSCO@2018": 1.62, "TSN@2018": 2.52, "TSS@2018": 2.7,
    "TTWO@2018": 4.96, "TWTR@2018": 1.3, "TXN@2018": 3.74, "TXT@2018": 5.81, "UA@2018": 10.98, "UAA@2018": 10.5, "UAL@2018": 3.16,
    "UDR@2018": 1.45, "UHS@2018": 8.6, "ULTA@2018": 9.69, "UNH@2018": 2.51, "UNM@2018": 3.73, "UNP@2018": 4.26, "UPS@2018": 2.02,
    "URI@2018": 8.87, "USB@2018": 1.06, "UTX@2018": 3.19, "V@2018": 2.52, "VAR@2018": 2.83, "VFC@2018": 3.49, "VIAB@2018": 8.27,
    "VLO@2018": 6.84, "VMC@2018": 6.53, "VNO@2018": 4.3, "VRSK@2018": 7.9, "VRSN@2018": 10.69, "VRTX@2018": 4.74, "VTR@2018": 3.0,
    "VZ@2018": 1.23, "WAT@2018": 6.38, "WBA@2018": 5.33, "WCG@2018": 4.33, "WDC@2018": 4.41, "WEC@2018": 2.45, "WELL@2018": 3.87,
    "WFC@2018": 0.66, "WHR@2018": 4.74, "WLTW@2018": 6.15, "WM@2018": 4.29, "WMB@2018": 1.37, "WMT@2018": 0.69, "WRK@2018": 2.12,
    "WU@2018": 8.1, "WY@2018": 2.51, "WYNN@2018": 9.1, "XEC@2018": 8.37, "XEL@2018": 1.09, "XLNX@2018": 7.14, "XOM@2018": 0.96,
    "XRAY@2018": 5.67, "XRX@2018": 26.68, "XYL@2018": 3.93, "YUM@2018": 3.01, "ZBH@2018": 4.21, "ZION@2018": 2.31, "ZTS@2018": 2.57,
    "A@2015": 5.48, "AA@2015": 5.43, "AABA@2017": 2.12, "AAL@2015": 4.41, "AAP@2015": 8.94, "AAPL@2015": 0.38, "ABBV@2015": 2.19,
    "ABC@2015": 5.5, "ABT@2015": 1.75, "ACN@2015": 3.19, "ADBE@2015": 2.71, "ADI@2015": 4.56, "ADM@2015": 2.4, "ADP@2015": 3.19,
    "ADS@2015": 14.04, "ADSK@2015": 5.51, "ADT@2015": 1.67, "AEE@2015": 2.18, "AEP@2015": 2.68, "AES@2015": 3.53, "AET@2015": 4.95,
    "AFL@2015": 1.52, "AGN@2015": 1.24, "AIG@2015": 1.29, "AIV@2015": 5.61, "AIZ@2015": 11.78, "AKAM@2015": 4.63, "ALL@2015": 3.81,
    "ALLE@2015": 8.02, "ALXN@2015": 4.55, "AMAT@2015": 3.57, "AME@2015": 5.59, "AMG@2015": 19.67, "AMGN@2015": 3.05, "AMP@2015": 5.88,
    "AMT@2015": 3.45, "AMZN@2015": 0.57, "AN@2015": 11.59, "ANDV@2017": 3.13, "ANTM@2015": 4.51, "AON@2015": 2.51, "APA@2015": 2.45,
    "APC@2015": 1.13, "APD@2015": 4.19, "APH@2015": 2.5, "ARG@2015": 0.71, "ATVI@2015": 0.69, "AVB@2015": 4.9, "AVGO@2015": 1.71,
    "AVY@2015": 7.69, "AXP@2015": 4.24, "AZO@2015": 10.03, "BA@2015": 3.44, "BAC@2015": 1.02, "BAX@2015": 2.76, "BBBY@2015": 23.48,
    "BBT@2015": 1.16, "BBY@2015": 2.45, "BCR@2015": 3.2, "BDX@2015": 4.25, "BEN@2015": 2.2, "BF.B@2015": 3.44, "BHI@2015": 1.62,
    "BIIB@2015": 10.69, "BK@2015": 2.5, "BLK@2015": 6.26, "BLL@2015": 2.6, "BMY@2015": 1.09, "BRCM@2015": 0.94, "BRK.B@2015": 1.78,
    "BSX@2015": 1.37, "BWA@2015": 4.92, "BXLT@2015": 1.26, "BXP@2015": 3.73, "C@2015": 1.14, "CA@2015": 1.52, "CAG@2015": 3.65,
    "CAH@2015": 4.97, "CAM@2015": 1.49, "CAT@2015": 3.66, "CB@2015": 0.77, "CBS@2015": 4.8, "CCE@2015": 2.91, "CCI@2015": 2.02,
    "CCL@2015": 1.93, "CELG@2015": 0.71, "CERN@2015": 1.17, "CF@2015": 6.82, "CHD@2015": 4.81, "CHK@2015": 27.29, "CHRW@2015": 4.62,
    "CI@2015": 3.81, "CINF@2015": 4.26, "CL@2015": 1.65, "CLX@2015": 3.45, "CMA@2015": 7.31, "CMCSA@2015": 2.34, "CME@2015": 3.15,
    "CMG@2015": 1.62, "CMI@2015": 7.57, "CMS@2015": 1.38, "CNP@2015": 1.3, "CNX@2015": 3.31, "COF@2015": 2.03, "COG@2015": 2.15,
    "COL@2015": 2.64, "COP@2015": 1.55, "COST@2015": 3.07, "CPB@2015": 2.58, "CPGX@2015": 2.9, "CRM@2015": 2.29, "CSCO@2015": 0.87,
    "CSRA@2015": 1.74, "CSX@2015": 1.36, "CTAS@2015": 9.7, "CTL@2015": 9.41, "CTSH@2015": 1.88, "CTXS@2015": 2.27, "CVC@2015": 1.58,
    "CVS@2015": 1.96, "CVX@2015": 1.03, "D@2015": 1.29, "DAL@2015": 2.22, "DD@2015": 0.72, "DE@2015": 4.76, "DFS@2015": 6.66,
    "DG@2015": 7.74, "DGX@2015": 7.15, "DHI@2015": 4.69, "DHR@2015": 3.62, "DIS@2015": 1.36, "DISCA@2015": 2.01, "DISCK@2015": 2.03,
    "DLPH@2015": 1.31, "DLTR@2015": 5.24, "DNB@2015": 12.29, "DO@2015": 10.65, "DOV@2015": 5.7, "DOW@2015": 1.45, "DRI@2015": 7.32,
    "DTE@2015": 3.41, "DUK@2015": 1.2, "DVA@2015": 6.58, "DVN@2015": 1.52, "EA@2015": 4.04, "EBAY@2015": 2.93, "ECL@2015": 4.64,
    "ED@2015": 2.7, "EFX@2015": 6.68, "EIX@2015": 3.06, "EL@2015": 6.58, "EMC@2015": 1.98, "EMN@2015": 9.17, "EMR@2015": 3.65,
    "ENDP@2015": 21.28, "EOG@2015": 2.95, "EQIX@2015": 8.45, "EQR@2015": 1.65, "EQT@2015": 1.35, "ES@2015": 2.15, "ESRX@2015": 1.19,
    "ESS@2015": 6.85, "ESV@2015": 43.87, "ETFC@2015": 1.32, "ETN@2015": 2.93, "ETR@2015": 2.49, "EW@2015": 2.84, "EXC@2015": 1.18,
    "EXPD@2015": 3.86, "EXPE@2015": 6.09, "F@2015": 4.18, "FAST@2015": 1.2, "FB@2015": 1.24, "FCX@2015": 1.64, "FDX@2015": 5.13,
    "FE@2015": 1.11, "FFIV@2015": 4.52, "FIS@2015": 2.12, "FISV@2015": 2.01, "FITB@2015": 1.2, "FLIR@2015": 4.78, "FLR@2015": 4.18,
    "FLS@2015": 8.0, "FMC@2015": 5.69, "FOSL@2015": 18.62, "FOX@2015": 1.36, "FOXA@2015": 1.34, "FSLR@2015": 9.48, "FTI@2015": 3.63,
    "FTR@2015": 133.3, "GAS@2015": 0.78, "GD@2015": 4.88, "GE@2015": 3.04, "GGP@2015": 2.44, "GILD@2015": 2.78, "GIS@2015": 1.52,
    "GLW@2015": 3.98, "GM@2015": 1.29, "GMCR@2015": 0.97, "GME@2015": 3.39, "GOOG@2015": 0.97, "GOOGL@2015": 0.59, "GPC@2015": 4.31,
    "GPS@2015": 2.44, "GRMN@2015": 8.13, "GS@2015": 3.15, "GT@2015": 10.58, "GWW@2015": 8.6, "HAL@2015": 2.13, "HAR@2015": 2.96,
    "HAS@2015": 4.96, "HBAN@2015": 3.24, "HBI@2015": 10.68, "HCA@2015": 3.9, "HCP@2015": 3.07, "HD@2015": 1.74, "HES@2015": 4.34,
    "HIG@2015": 2.39, "HOG@2015": 5.1, "HON@2015": 4.55, "HOT@2015": 1.3, "HP@2015": 4.34, "HPE@2015": 2.3, "HPQ@2015": 2.63,
    "HRB@2015": 4.53, "HRL@2015": 2.55, "HRS@2015": 4.07, "HSIC@2015": 5.48, "HST@2015": 2.98, "HSY@2015": 4.68, "HUM@2015": 14.51,
    "IBM@2015": 4.06, "ICE@2015": 2.4, "IFF@2015": 4.6, "ILMN@2015": 8.28, "INTC@2015": 1.36, "INTU@2015": 4.33, "IP@2015": 2.55,
    "IPG@2015": 4.04, "IR@2015": 2.44, "IRM@2015": 6.37, "ISRG@2015": 3.9, "ITW@2015": 4.23, "IVZ@2015": 2.17, "JBHT@2015": 22.45,
    "JCI@2015": 1.37, "JEC@2015": 7.71, "JNJ@2015": 1.41, "JNPR@2015": 1.45, "JPM@2015": 1.76, "JWN@2015": 2.34, "K@2015": 0.64,
    "KDP@2018": 1.8, "KEY@2015": 2.85, "KHC@2015": 2.21, "KIM@2015": 2.41, "KLAC@2015": 5.88, "KMB@2015": 2.1, "KMI@2015": 1.83,
    "KMX@2015": 8.56, "KO@2015": 0.73, "KORS@2015": 3.26, "KR@2015": 1.44, "KSS@2015": 4.0, "KSU@2015": 5.09, "L@2015": 4.17,
    "LB@2015": 2.53, "LEG@2015": 5.58, "LEN@2015": 3.92, "LH@2015": 7.12, "LLL@2015": 2.94, "LLTC@2015": 1.12, "LLY@2015": 4.5,
    "LM@2015": 8.92, "LMT@2015": 1.94, "LNC@2015": 2.89, "LOW@2015": 3.29, "LRCX@2015": 4.23, "LUV@2015": 1.43, "LVLT@2015": 1.04,
    "LYB@2015": 3.18, "M@2015": 2.85, "MA@2015": 2.23, "MAC@2015": 6.49, "MAR@2015": 3.01, "MAS@2015": 3.37, "MAT@2015": 3.37,
    "MCD@2015": 1.91, "MCHP@2015": 2.23, "MCK@2015": 12.31, "MCO@2015": 4.61, "MDLZ@2015": 0.91, "MDT@2015": 1.16, "MET@2015": 1.86,
    "MHK@2015": 10.18, "MJN@2015": 1.31, "MKC@2015": 2.79, "MLM@2015": 7.15, "MMC@2015": 3.23, "MMM@2015": 2.53, "MNK@2015": 25.02,
    "MNST@2015": 1.26, "MO@2015": 1.44, "MON@2015": 0.75, "MOS@2015": 2.56, "MPC@2015": 5.46, "MRK@2015": 1.61, "MRO@2015": 2.15,
    "MS@2015": 1.8, "MSFT@2015": 0.95, "MSI@2015": 5.26, "MTB@2015": 5.04, "MU@2015": 2.53, "MUR@2015": 3.52, "MYL@2015": 3.22,
    "NAVI@2015": 7.68, "NBL@2015": 5.64, "NDAQ@2015": 1.73, "NEE@2015": 1.12, "NEM@2015": 2.41, "NFLX@2015": 2.83, "NFX@2015": 3.26,
    "NI@2015": 1.93, "NKE@2015": 1.36, "NLSN@2015": 2.87, "NOC@2015": 5.79, "NOV@2015": 3.75, "NRG@2015": 6.96, "NSC@2015": 5.1,
    "NTAP@2015": 6.05, "NTRS@2015": 8.19, "NUE@2015": 4.98, "NVDA@2015": 0.49, "NWL@2015": 13.88, "NWS@2015": 1.79, "NWSA@2015": 2.03,
    "O@2015": 0.91, "OI@2015": 8.04, "OKE@2015": 2.05, "OMC@2015": 2.05, "ORCL@2015": 2.2, "ORLY@2015": 1.99, "OXY@2015": 1.23,
    "PAYX@2015": 2.12, "PBCT@2015": 3.01, "PBI@2015": 5.5, "PCAR@2015": 3.12, "PCG@2015": 3.63, "PCL@2015": 2.22, "PCP@2015": 0.75,
    "PDCO@2015": 3.5, "PEG@2015": 2.25, "PEP@2015": 1.74, "PFE@2015": 2.03, "PFG@2015": 2.61, "PG@2015": 1.03, "PGR@2015": 4.41,
    "PH@2015": 5.8, "PHM@2015": 5.06, "PKI@2015": 6.78, "PLD@2015": 2.85, "PM@2015": 3.13, "PNC@2015": 4.85, "PNR@2015": 3.6,
    "PNW@2015": 3.73, "POM@2015": 2.25, "PPG@2015": 3.79, "PPL@2015": 1.45, "PRGO@2015": 5.02, "PRU@2015": 2.51, "PSA@2015": 4.14,
    "PSX@2015": 3.72, "PVH@2015": 12.35, "PWR@2015": 6.92, "PX@2015": 3.02, "PXD@2015": 1.93, "PYPL@2015": 1.12, "QCOM@2015": 3.08,
    "QRVO@2015": 6.41, "R@2015": 14.12, "RAI@2015": 1.06, "RCL@2015": 4.21, "REGN@2015": 8.2, "RF@2015": 2.08, "RHI@2015": 8.51,
    "RHT@2015": 0.55, "RIG@2015": 14.62, "RL@2015": 9.02, "ROK@2015": 6.79, "ROP@2015": 6.71, "ROST@2015": 3.12, "RRC@2015": 4.8,
    "RSG@2015": 4.3, "RTN@2015": 4.24, "SBUX@2015": 1.34, "SCG@2015": 5.27, "SCHW@2015": 1.1, "SE@2015": 1.67, "SEE@2015": 7.82,
    "SHW@2015": 2.6, "SIG@2015": 23.14, "SJM@2015": 4.43, "SLB@2015": 1.48, "SLG@2015": 6.71, "SNA@2015": 10.72, "SNDK@2015": 1.45,
    "SNI@2015": 3.27, "SO@2015": 1.06, "SPG@2015": 3.81, "SPGI@2016": 3.55, "SPLS@2015": 5.77, "SRCL@2015": 17.39, "SRE@2015": 2.11,
    "STI@2015": 0.93, "STJ@2015": 0.9, "STT@2015": 4.42, "STX@2015": 5.8, "STZ@2015": 4.57, "SWK@2015": 6.67, "SWKS@2015": 4.0,
    "SWN@2015": 8.21, "SYF@2015": 2.98, "SYK@2015": 4.25, "SYMC@2015": 2.3, "SYY@2015": 1.83, "T@2015": 2.2, "TAP@2015": 3.29,
    "TDC@2015": 2.88, "TE@2015": 1.87, "TEL@2015": 5.37, "TGNA@2015": 2.46, "TGT@2015": 3.52, "THC@2015": 9.1, "TIF@2015": 7.78,
    "TJX@2015": 2.38, "TMK@2015": 8.95, "TMO@2015": 3.96, "TPR@2017": 4.0, "TRIP@2015": 5.59, "TROW@2015": 4.4, "TRV@2015": 5.7,
    "TSCO@2015": 1.62, "TSN@2015": 2.52, "TSS@2015": 2.7, "TWC@2015": 2.64, "TWX@2015": 0.54, "TXN@2015": 3.74, "TXT@2015": 5.81,
    "UA@2015": 2.15, "UAL@2015": 3.16, "UHS@2015": 8.6, "UNH@2015": 2.51, "UNM@2015": 3.73, "UNP@2015": 4.26, "UPS@2015": 2.02,
    "URBN@2015": 7.21, "URI@2015": 8.87, "USB@2015": 1.06, "UTX@2015": 3.19, "V@2015": 2.52, "VAR@2015": 2.83, "VFC@2015": 3.49,
    "VIAB@2015": 8.27, "VLO@2015": 6.84, "VMC@2015": 6.53, "VNO@2015": 4.3, "VRSK@2015": 7.9, "VRSN@2015": 10.69, "VRTX@2015": 4.74,
    "VTR@2015": 3.0, "VZ@2015": 1.23, "WAT@2015": 6.38, "WBA@2015": 5.33, "WDC@2015": 4.41, "WEC@2015": 2.45, "WFC@2015": 0.66,
    "WFM@2015": 1.71, "WHR@2015": 4.74, "WM@2015": 4.29, "WMB@2015": 3.07, "WMT@2015": 0.69, "WRK@2015": 3.02, "WU@2015": 8.1,
    "WY@2015": 2.51, "WYND@2018": 1.62, "WYNN@2015": 9.1, "XEC@2015": 8.37, "XEL@2015": 1.09, "XL@2015": 1.54, "XLNX@2015": 7.14,
    "XOM@2015": 0.96, "XRAY@2015": 5.67, "XRX@2015": 5.49, "XYL@2015": 3.93, "YUM@2015": 3.01, "ZBH@2015": 4.21, "ZION@2015": 2.31,
    "ZTS@2015": 2.57,
}

#: For a dated symbol that could not be measured: the 90th percentile of those that could.
UNMEASURED_HALF_SPREAD_BPS_DATED = 8.26

# Day 3 Data Note — Spend It Right (EnCode 2027)

- **Team Name:** Mugiwara no Ichimi
- **Submission Date:** `2026-12-26`
- **Status:** Locked *(split dates, random seed, result measure, and unseen creator list cannot change without mentor approval)*

---

## 1. Data Sources

All data is publicly available YouTube creator and video metadata collected across **four non-overlapping genre chunks** via the official **YouTube Data API v3** (`channels`, `playlistItems`, and `videos` endpoints), then re-fetched cleanly and uniformly in a single pass with `reproduce_dataset.py` using only the public `channel_id` + team-assigned `Genre` seed list (`channels_seed_final.csv`).

| Source | Role | Details |
| :--- | :--- | :--- |
| **YouTube Data API v3** | Primary & final source | Official endpoints: `channels.list` (`snippet,contentDetails,statistics`), `playlistItems.list` (`contentDetails`), `videos.list` (`snippet,contentDetails,statistics,liveStreamingDetails`) |
| `channels_seed_final.csv` | Seed input (shareable) | `750` unique public YouTube `channel_id`s and team-assigned `Genre` labels (no scraped metrics redistributed) |
| `reproduce_dataset.py` | Reproducible fetch script | Official API reproduction script with resumable checkpoints and multi-key failover; enforces identical date window, pure API-fact filtering, and exact 20-col / 11-col output schema |

---

## 2. Licences & Platform Compliance

- **Licence / Terms:** **YouTube API Services Developer Policies** and **YouTube Terms of Service**.
- **Compliance:**
  - Data comes solely from the official public YouTube Data API v3 — no forbidden scraping or bypass methods were used.
  - Because YouTube Developer Policies restrict redistributing raw YouTube API response payloads publicly, the repository shares **`reproduce_dataset.py`**, **`channels_seed_final.csv`** (`channel_id` + `Genre` only), **`unseen_creators.csv`**, and saved model predictions *(per PS p. 10)*.
  - Data is used **strictly for this challenge**. No private-individual profiling, creator outreach, or sensitive-attribute inference is performed *(PS p. 11)*.
  - API keys are stored locally in `.env` and never committed.

---

## 3. Dates Covered & Collection Date

- **Upload date window covered (UTC):** **`2024-01-01T00:00:05Z` → `2026-12-26T11:46:17Z`** *(strictly filtered to `2024-01-01T00:00:00Z` – `2026-12-26T23:59:59Z`)*
- **Collection date (single-snapshot anchor):** **`2026-12-26`**

---

## 4. Dataset Size & PS Minimum Requirements

| PS Minimum Requirement (p. 6–7) | Required | Our Final Dataset | Status |
| :--- | :--- | :--- | :--- |
| Creators | `>= 300` | **`750`** unique channels | Pass |
| Posts per creator | `>= 40` | All **`750 / 750`** pass (`0` below 40) | Pass |
| History span per creator | `>= 12` months (`365` days) | All **`750 / 750`** pass (`0` below 365 days) | Pass |
| Post date, title/caption, result | Required per post | **`530,876 / 530,876`** complete (`0` missing) | Pass |
| Follower count snapshot per creator | 1 snapshot per creator | **`750 / 750`** complete (`0` missing) | Pass |
| Rate-card price bands represented | `>= 3` of 5 bands | **`5 / 5`** bands represented | Pass |

### Overall Counts
- **Videos (`videos.csv`, 20 cols):** **`530,876`** unique rows (`0` duplicates, `0` orphan `channel_id` references)
  - **`2024`:** `129,484` | **`2025`:** `179,325` | **`2026`:** `222,067`
  - **Format:** **`328,822`** Shorts (`0 < duration_second <= 180`, `61.9%`) | **`202,054`** long-form (`>180s`, `38.1%`)
- **Channels (`channels.csv`, 11 cols):** **`750`** unique rows (`0` duplicates, `0` `videos_collected_count` mismatches)

### Rate-Card Price Bands (All 5 Represented)
| Follower Band (Price / Post) | Total Channels | Unseen (10%) |
| :--- | ---: | ---: |
| <10,000 (₹5,000) | 95 | 8 |
| 10,000–49,999 (₹12,000) | 96 | 11 |
| 50,000–249,999 (₹40,000) | 143 | 6 |
| 250,000–999,999 (₹120,000) | 192 | 22 |
| 1,000,000+ (₹300,000) | 224 | 28 |

### Genre Breakdown (11 Labels, 0 Missing)
| Genre | Total Channels | Unseen Channels | Total Videos |
| :--- | ---: | ---: | ---: |
| `Tech and Gaming` | 267 | 21 | 143,888 |
| `Fashion and Beauty` | 180 | 20 | 77,231 |
| `Automotives, EV & Vehicles` | 55 | 2 | 38,578 |
| `Political & Current Affairs` | 52 | 4 | 106,314 |
| `sports` | 49 | 12 | 90,066 |
| `Home Improvement, DIY & Gardening` | 46 | 5 | 16,629 |
| `fashion_style` | 43 | 6 | 41,800 |
| `Photography & Filmmaking` | 41 | 2 | 9,477 |
| `cooking_food` | 9 | 1 | 2,610 |
| `fitness` | 5 | 2 | 2,864 |
| `travel` | 3 | 0 | 1,419 |

---

## 5. Known Gaps, Filtering Rules & Limits

### Pure API-Fact Filtering (Zero Text/Tag/Description Heuristics)
Rows were excluded **strictly** using official YouTube Data API v3 facts — **no** title, tag, description, or duration-cap heuristics were used:
- `api_live_streaming_details` (`actualStartTime` or `scheduledStartTime` present — confirmed livestreams/premieres): **`37,546`** dropped
- `api_lbc_upcoming` / `api_lbc_live` (`liveBroadcastContent != 'none'`): **`94`** dropped
- `zero_or_invalid_duration` (`P0D` / `<= 0s` / invalid ISO duration): **`0`** dropped
- `missing_view_count`: **`0`** dropped
- `outside_date_window` (outside `2024-01-01` – `2026-12-26` UTC): **`0`** dropped
- **4 channels dropped** for failing `>= 40` posts or `>= 365` days span after API-confirmed livestream removal: `UCDFCpzs71ziH52_FcL2eTNA`, `UCF_nnwhE146-YtuJtXwsFvQ`, `UCLey6zjK3FG21WSQqq06_JQ`, `UCldScWaC5wcLM-xrS2YmWxw`.

### Remaining Missing Values (Genuine Platform Blanks)
- **`videos.csv` (`530,876` rows — 16 / 20 cols are 100.00% complete):**
  - `tags`: **`225,912`** (`42.55%`) — creator did not add tags
  - `description`: **`142,071`** (`26.76%`) — mostly Shorts uploaded with empty descriptions
  - `like_count`: **`35,997`** (`6.78%`) — hidden by creator
  - `comment_count`: **`1,102`** (`0.21%`) — comments disabled (`0` = enabled with zero comments)
- **`channels.csv` (`750` rows — 10 / 11 cols are 100.00% complete):**
  - `country`: **`110`** (`14.7%`) — unset by creator

### Structural Limitations & Honesty Notes
- **Single-date snapshot:** `view_count`, `like_count`, `comment_count`, and `subscriber_count` are point-in-time snapshots collected on `2026-12-26`, not historical daily snapshots.
- **Re-run drift:** Re-running `reproduce_dataset.py` on a future date will return slightly updated live counts and omit videos deleted or made private since `2026-12-26`.
- **Genre label naming:** `Fashion and Beauty` (180 channels) and `fashion_style` (43 channels) originated from separate source batches and remain distinct labels in this dataset; `Genre` is assigned 1-to-1 per channel.
- **Dropped raw columns:** `made_for_kids`, `privacy_status`, `default_language`, `default_audio_language`, and `hidden_subscriber_count` were removed from the final schema (not consistently available or constant across chunks).
- **Fundamental limitation (PS p. 11):** *Past posts suggest what may work; they do not prove what will.*

---

## 6. Result Measure, Split Dates & Single-Date Exceptions *(LOCKED)*

- **Chosen result measure (PS p. 12 Rule 1):** **`view_count`** (used consistently across Influencer Intel, Campaign Auditor, and Spending Plan).
- **Single-date collection buffer (PS p. 12 Rule 2):** Anchor date **`2026-12-26`** minus `30` days = **`2026-11-26`**. All posts published **`2026-11-27` → `2026-12-26`** are excluded from final scoring so every scored post has at least 30 days of view accumulation.

| Split | Start Date (UTC) | End Date (UTC) | Length | Seen Creators (`675`) | Unseen Creators (`75`) | Total Videos |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: |
| **Training** | `2024-01-01` | `2026-08-06` | ~31.2 months | 380,298 | 55,005 | **435,303** |
| **Tuning** | `2026-08-07` | `2026-10-01` | 8 weeks (56 days) | 30,426 | 5,273 | **35,699** |
| **Final Test** | `2026-10-02` | `2026-11-26` | 8 weeks (56 days) | 33,425 | 5,117 | **38,542** |
| *30-day buffer (excluded)* | `2026-11-27` | `2026-12-26` | 30 days | 18,528 | 2,804 | 21,332 |

### 5 Trend Scout & Spending Plan Evaluation Dates *(PS p. 14–15)*
First day of each of the first five weeks of the final test:
- **Week 1:** `2026-10-02`
- **Week 2:** `2026-10-09`
- **Week 3:** `2026-10-16`
- **Week 4:** `2026-10-23`
- **Week 5:** `2026-10-30`

### Mandatory PS p. 12 Rule 4 Declarations
1. **Later follower count exception:** `subscriber_count` (snapshot from `2026-12-26`) is used **only** for the rate-card pricing bands and the most-followed baseline — **never** as a model input feature.
2. **7-day lag exception for single-date snapshots:** For earlier posts, the final snapshot `view_count` is used **only** for posts published **at least 7 days before** the prediction date.
3. **Usual-result baseline (PS p. 12 Rule 6):** Median `view_count` of the creator's latest 10 allowed posts; score only posts that have at least 10 such prior posts.

---

## 7. Random Seed & Held-Out Unseen Creators *(LOCKED)*

- **Random seed:** **`42`**
- **Selection method (PS p. 12 Rule 3):** Pure uniform random sample of **10%** of the `750` sorted `channel_id`s (`random.Random(42).sample(sorted(channel_ids), 75)`).
- **Held-out count:** **`75` unseen creators** (completely excluded from training and tuning; saved separately in `unseen_creators.csv`).

| # | `channel_id` | Handle | Channel Title | Genre | Rate-Card Band | Videos |
| ---: | :--- | :--- | :--- | :--- | :--- | ---: |
| 1 | `UC-uNVV92llYIMC5-ZUF0Q4w` | `@uyenninh` | Uyen Ninh | fashion_style | 1,000,000+ (₹300,000) | 857 |
| 2 | `UC15sF31QE-7rooIlSKnTq_w` | `@mskvlogs` | MSK | Automotives, EV & Vehicles | 1,000,000+ (₹300,000) | 358 |
| 3 | `UC1BRfspxh8YVyehOJY7hTHg` | `@ourcottagegarden` | Our Cottage Garden | Home Improvement, DIY & Gardening | 50,000–249,999 (₹40,000) | 135 |
| 4 | `UC1VROeXSj_kwxj9n3nkZQ_Q` | `@로켓up` | 로켓업 | sports | 10,000–49,999 (₹12,000) | 304 |
| 5 | `UC1es5fp8FEK1L0EgHjCvmtQ` | `@raiders` | Raiders | sports | 250,000–999,999 (₹120,000) | 2,987 |
| 6 | `UC2d7ZoQ74VaqZqy-QIxD7jQ` | `@aburamezin` | aburamezin | sports | 1,000,000+ (₹300,000) | 1,674 |
| 7 | `UC3-eM8KKxWTn9bpsVhymBnA` | `@drsandeshguptadermatologist` | Dr Sandesh Gupta Dermatologist | Fashion and Beauty | 50,000–249,999 (₹40,000) | 236 |
| 8 | `UC5fcjujOsqD-126Chn_BAuA` | `@sundaysarthak` | Sarthak Goswami | Political & Current Affairs | 1,000,000+ (₹300,000) | 1,433 |
| 9 | `UC62JkXHx9XQ7JwnBofJ1deg` | `@aarzookhurana` | Aarzoo Khurana | Photography & Filmmaking | 50,000–249,999 (₹40,000) | 441 |
| 10 | `UC64wJ9qFHmFSaHFeGt_7J1A` | `@shaikhlifestyle` | Shaikh Lifestyle | Fashion and Beauty | 250,000–999,999 (₹120,000) | 66 |
| 11 | `UC6_hA0J3IiI7midWTbH1ffw` | `@jenigaming2` | JENI GAMING 2.0 | Tech and Gaming | 250,000–999,999 (₹120,000) | 78 |
| 12 | `UC73sF-7Ihcs1HpnXEEXZ2ew` | `@brookemonk` | Brooke Monk | fashion_style | 1,000,000+ (₹300,000) | 5,184 |
| 13 | `UC79xma_iOHzY8I8ciSfBnhA` | `@retroattackff` | RETRO ATTACK FF | Tech and Gaming | 50,000–249,999 (₹40,000) | 1,076 |
| 14 | `UC7_YxT-KID8kRbqZo7MyscQ` | `@markiplier` | Markiplier | Tech and Gaming | 1,000,000+ (₹300,000) | 354 |
| 15 | `UC7kS1OPR87fiZsRy7mmiljQ` | `@busfahrer_michel` | BUSFAHRER MICHEL | fashion_style | 10,000–49,999 (₹12,000) | 608 |
| 16 | `UC7t6QJ4u8qF8pI-vibX-BUQ` | `@workoutbody` | WORKOUT | fitness | 1,000,000+ (₹300,000) | 755 |
| 17 | `UC8PtIkcWwP33gxJLKLLkx8w` | `@claudioamorandi` | PROGRESSO CRISTÃO | fashion_style | 250,000–999,999 (₹120,000) | 785 |
| 18 | `UC9h8BDcXwkhZtnqoQJ7PggA` | `@warographics643` | WarFronts | Political & Current Affairs | 1,000,000+ (₹300,000) | 748 |
| 19 | `UCBAdIUY4r-BWKjH4_agihUg` | `@simranskincare` | Simran Skincare | Fashion and Beauty | <10,000 (₹5,000) | 537 |
| 20 | `UCCdRHTOSx50HFbA4NQLe1yg` | `@krystallee` | krystallee | Fashion and Beauty | 250,000–999,999 (₹120,000) | 692 |
| 21 | `UCD2DXey1TK7rev4VGOBvT_g` | `@hamid-tgamingofficial` | HAMID-T GAMING | Tech and Gaming | 1,000,000+ (₹300,000) | 930 |
| 22 | `UCDGdRHdLtV7VS_nWg9C2RVA` | `@theanneclutz` | Anne Clutz | Fashion and Beauty | 1,000,000+ (₹300,000) | 179 |
| 23 | `UCFmgp2_vGVxTYwjmPdFzsmQ` | `@a7_3ditz` | A7 EDITZ | sports | 1,000,000+ (₹300,000) | 1,100 |
| 24 | `UCGIY_O-8vW4rfX98KlMkvRg` | `@nintendoamerica` | Nintendo of America | Tech and Gaming | 1,000,000+ (₹300,000) | 1,848 |
| 25 | `UCHSTXz3yR-lS-k1rHRZZE8g` | `@savyytech` | SavyyTech | Tech and Gaming | <10,000 (₹5,000) | 239 |
| 26 | `UCHcPqfkHN6NbWIK64HCw-Lg` | `@top_baller` | Top Baller | sports | 250,000–999,999 (₹120,000) | 312 |
| 27 | `UCHgAPkVKccAwslvFV3ON2Yg` | `@markdobry` | Mark Dobry | sports | 10,000–49,999 (₹12,000) | 780 |
| 28 | `UCHyu2gwfAkOXWroIjvxVUCg` | `@adda247-skills` | Adda247 Skills | Political & Current Affairs | 1,000,000+ (₹300,000) | 1,437 |
| 29 | `UCIBp7eB3u-3h1exkj5y4loA` | `@acoreanabeauty` | A Coreana Beauty 소연뷰티 | Fashion and Beauty | 250,000–999,999 (₹120,000) | 116 |
| 30 | `UCITzb2KRTgPundoSqGeCTvQ` | `@aartikushwaha_` | Aarti Kushwaha | Fashion and Beauty | 250,000–999,999 (₹120,000) | 417 |
| 31 | `UCIngjspmxHrRyxSAfPFaiCg` | `@sol-u4r` | Solo Niya | Tech and Gaming | 10,000–49,999 (₹12,000) | 2,069 |
| 32 | `UCJZTjBlrnDHYmf0F-eYXA3Q` | `@selfsufficientme` | Self Sufficient Me | Home Improvement, DIY & Gardening | 1,000,000+ (₹300,000) | 237 |
| 33 | `UCL31Vp4aaBwxmIM3lRtF3aA` | `@ashpd` | Ash Pd | Tech and Gaming | 10,000–49,999 (₹12,000) | 665 |
| 34 | `UCM-griDiY16_LqjS647XgRg` | `@fru.` | Fru | Tech and Gaming | 1,000,000+ (₹300,000) | 55 |
| 35 | `UCMDPvpD-R1_isb1o0ua15ig` | `@benaturalrekha` | BE NATURAL | Fashion and Beauty | 1,000,000+ (₹300,000) | 741 |
| 36 | `UCNCt7OwFASGQsvUIK7o4VDQ` | `@swishyhoopz` | Swishyyy | sports | 10,000–49,999 (₹12,000) | 238 |
| 37 | `UCNUVn--qnZbXktUx8Wfleow` | `@uniqueselfglowhub` | Unique Self Glow | Fashion and Beauty | <10,000 (₹5,000) | 142 |
| 38 | `UCRj4Myhvo_GijE9hiCnTwLA` | `@draamnaadel` | Dr Adel | Fashion and Beauty | 50,000–249,999 (₹40,000) | 696 |
| 39 | `UCS37r4Mi9qzChGYHrM4AqwA` | `@victoryoutdoorservices` | Victory Outdoor Services | Home Improvement, DIY & Gardening | 250,000–999,999 (₹120,000) | 496 |
| 40 | `UCSSfq3nNRhpV7uh0NfBYxvg` | `@remainings` | Remainings | Tech and Gaming | 1,000,000+ (₹300,000) | 64 |
| 41 | `UCT_yBgKSiwb3WP4ACPnF5nA` | `@wgowshipping` | What's Going on With Shipping? | Political & Current Affairs | 250,000–999,999 (₹120,000) | 667 |
| 42 | `UCTndv7lFuhH_rz4o-7FbIeg` | `@cricstatsanalyser` | CricStats Analyser - தமிழ் | sports | 10,000–49,999 (₹12,000) | 552 |
| 43 | `UCU0Wvp0mlA_D5fNH5IR8Ftw` | `@tyrgojym` | Tyr Rex | fashion_style | 250,000–999,999 (₹120,000) | 929 |
| 44 | `UCUIhqKmzi7IBRcL4w6nTb_w` | `@usecodergrr` | RGRR | Tech and Gaming | 10,000–49,999 (₹12,000) | 199 |
| 45 | `UCV11AccJeiMX4ZyHErV2oPw` | `@designsbyifr` | Designs By IFR | Tech and Gaming | 250,000–999,999 (₹120,000) | 205 |
| 46 | `UCW3Ms3ZxVaZUniP-HifWCDg` | `@carrydepiegg` | Karry Kraft | Tech and Gaming | 1,000,000+ (₹300,000) | 427 |
| 47 | `UCW4Yt5qtLNdqZDF1xu_8oqQ` | `@skinaa_skincare` | Skinaa Skin Care | Fashion and Beauty | <10,000 (₹5,000) | 683 |
| 48 | `UC_BoFBeorNkJnNdbtV7R5GA` | `@barefoodtim` | Tim Laielli | cooking_food | 1,000,000+ (₹300,000) | 443 |
| 49 | `UC_ebLnatS9Fje8LhydkCqOg` | `@electricvehiclesindia` | Electric Vehicles India | Automotives, EV & Vehicles | 250,000–999,999 (₹120,000) | 398 |
| 50 | `UCbYpEeYd9_2pYH6buMgzX_w` | `@cetaphil` | Cetaphil | Fashion and Beauty | 10,000–49,999 (₹12,000) | 722 |
| 51 | `UCcCQaR2KEOjluaH9kbAV4fQ` | `@backyardathleticsusa` | Backyard Athletics | sports | 250,000–999,999 (₹120,000) | 1,781 |
| 52 | `UCcfo-u_B8dp6t-O_S1RcO7g` | `@mgame-` | MGAME | Tech and Gaming | 10,000–49,999 (₹12,000) | 223 |
| 53 | `UCgaF2riY92oXA1xPnptfqOw` | `@plantedinthegarden` | Planted in the Garden | Home Improvement, DIY & Gardening | 1,000,000+ (₹300,000) | 524 |
| 54 | `UCiuhDqBHhrWR8K9djO0cG4Q` | `@minukumariskin` | Minu Kumari \| Holistic Skin Educator | Fashion and Beauty | <10,000 (₹5,000) | 648 |
| 55 | `UCjapqJJ52F9o1UmPv_dXGtQ` | `@technicaljishan` | Technical Jishan | Tech and Gaming | 1,000,000+ (₹300,000) | 275 |
| 56 | `UCk8U-j3BoWWd9cny2YNe4jg` | `@helloshreee` | Helloshreee | Fashion and Beauty | 1,000,000+ (₹300,000) | 301 |
| 57 | `UCkNCSHBpYKXm1_2_yak54vw` | `@vitinfutebol` | Vitin Futebol | sports | 250,000–999,999 (₹120,000) | 295 |
| 58 | `UClPNxJe-0AGuRuCEo9eWn4w` | `@mohitgamingworld20` | MohiT GaminG WorlD | Tech and Gaming | 1,000,000+ (₹300,000) | 125 |
| 59 | `UCmNSSliNq-oP91tkOuvS6dw` | `@dermatologysurgeon` | Dr. Neera Nathan | Fashion and Beauty | 250,000–999,999 (₹120,000) | 447 |
| 60 | `UCmNmzwAELnmUeU64ftHZZVw` | `@noobdevilog` | NooB DeviL | Tech and Gaming | 10,000–49,999 (₹12,000) | 477 |
| 61 | `UCnaXMR7Tu3bj8cJ1ZzgcCTQ` | `@lordngaming` | LordN Gaming | Tech and Gaming | 250,000–999,999 (₹120,000) | 94 |
| 62 | `UCne78VKoI0vqOuwt-e3ngEg` | `@purebubblesskincare6579` | Pure Bubbles Skincare | Fashion and Beauty | <10,000 (₹5,000) | 85 |
| 63 | `UCpMYlwKcyFwc3nzjoOYyo_g` | `@nickibrown` | Nicki Brown | Fashion and Beauty | <10,000 (₹5,000) | 305 |
| 64 | `UCpotVH6rO7vpU4CbDC7iHsQ` | `@planetxgaming` | PlanetX Gaming | Tech and Gaming | <10,000 (₹5,000) | 316 |
| 65 | `UCqxHeobgJ-Pvz5cgnhbdIUg` | `@vishalogy_95` | Vishalogy | sports | 250,000–999,999 (₹120,000) | 1,721 |
| 66 | `UCr3nbwKfaBymD0fWXU_HpgA` | `@matgonian` | Matgonian | Tech and Gaming | 1,000,000+ (₹300,000) | 108 |
| 67 | `UCsCrgTwPv3kBrPF9omhQpzA` | `@workoutstart` | HOMEWORKOUT | fitness | 250,000–999,999 (₹120,000) | 1,112 |
| 68 | `UCtLpPnn0bg52IPFhzMwkvBw` | `@rabiaskincarechannel` | RABIA SKINCARE 2.0 | Fashion and Beauty | 1,000,000+ (₹300,000) | 235 |
| 69 | `UCujr_HrX3ThMb34DV5YXHIg` | `@markdenneyphoto` | Mark Denney | Photography & Filmmaking | 250,000–999,999 (₹120,000) | 161 |
| 70 | `UCvQN0_xeP2JqYwx1P6ZZGaw` | `@12.krystal` | KRYSTALL CHOUDHARY | Fashion and Beauty | 50,000–249,999 (₹40,000) | 816 |
| 71 | `UCwwqoGlaGI1_WpGvUFW7lcQ` | `@vfmradio107` | VFM RADIO 107 | sports | 1,000,000+ (₹300,000) | 18,266 |
| 72 | `UCxNw60YWZ0qy5zKa0yMhIuQ` | `@leeskincare7` | leeskin | Fashion and Beauty | 250,000–999,999 (₹120,000) | 203 |
| 73 | `UCxsfldHeBysg6PhWyUG6nBQ` | `@bouncebacktoabhii` | Bounce back to Abhii | fashion_style | 250,000–999,999 (₹120,000) | 2,086 |
| 74 | `UCz2e8E8lREYtYXFzZtvQ3HA` | `@proboii` | ProBoii | Tech and Gaming | 1,000,000+ (₹300,000) | 108 |
| 75 | `UCziz6FiCnkyQ810X7qXFMZw` | `@mrbuildit` | Mr. Build It | Home Improvement, DIY & Gardening | 1,000,000+ (₹300,000) | 193 |

---

## 8. Tools & Libraries Used So Far *(PS p. 11 Declaration)*

- **Language & libraries:** Python 3, `requests`, standard library (`csv`, `json`, `re`, `datetime`, `random`, `concurrent.futures`, `threading`, `pathlib`, `collections`).
- **Data source API:** YouTube Data API v3.
- **AI coding tools:** Antigravity (data auditing, cleaning, API reproduction script, and documentation).

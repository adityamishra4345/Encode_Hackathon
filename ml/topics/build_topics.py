"""
One-command builder & validator for the frozen 124-topic list (`ml/topics/`).

Usage:
    python build_topics.py --stage all          # runs seeds -> prototypes -> tune -> validate
    python build_topics.py --stage seeds        # creates local topic_seeds.json (gitignored)
    python build_topics.py --stage prototypes   # builds topic_prototypes.npy
    python build_topics.py --stage tune         # scores train_seen.csv, writes topics.csv
    python build_topics.py --stage validate     # checks 5 tuning dates, self-tests & 35k speed

Anti-leakage rule:
- Stages `seeds`, `prototypes`, and `tune` read ONLY `data/splits/train_seen.csv`
  (2024-01-01 to 2026-08-06 UTC).
- Stage `validate` reads `train_seen.csv` (>= 2026-06-12 lookback) and
  `tuning_seen.csv` (2026-08-07 to 2026-10-01 UTC).
- `final_test` and `buffer_30d` are NEVER read.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
csv.field_size_limit(sys.maxsize)

SCRIPT_DIR = Path(__file__).resolve().parent
SPLITS_DIR = SCRIPT_DIR.parent.parent / "data" / "splits"
TRAIN_PATH = SPLITS_DIR / "train_seen.csv"
TUNE_PATH = SPLITS_DIR / "tuning_seen.csv"

SEEDS_PATH = SCRIPT_DIR / "topic_seeds.json"
PROTO_PATH = SCRIPT_DIR / "topic_prototypes.npy"
TOPICS_CSV = SCRIPT_DIR / "topics.csv"

MODEL_ID = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MODEL_REV = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"

SEED = 42
MAX_EXAMPLES = 8
MIN_SEED_CREATORS = 5
BASE_THRESHOLD = 0.55
CAND_THRESHOLDS = [0.55, 0.52, 0.50, 0.48, 0.45]
CURVE_THRESHOLDS = [0.40, 0.45, 0.48, 0.50, 0.52, 0.55, 0.58, 0.60, 0.65, 0.70, 0.75]
FULL_WINDOWS = 16
MIN_POSTS_PER_WIN = 10
MIN_ACTIVE_WINDOWS = 13
MIN_CREATORS = 5
MAX_CREATOR_SHARE = 0.50
ENCODE_BATCH = 512
CHUNK_SIZE = 32768

TUNE_DATES = [
    date(2026, 8, 7),
    date(2026, 8, 14),
    date(2026, 8, 21),
    date(2026, 8, 28),
    date(2026, 9, 4),
]

# Strictly unambiguous seed queries used ONLY to pick clean real train_seen.csv examples.
# (Runtime topic_map() uses multilingual embeddings, NOT these regexes.)
# Tuple: (slug, label, expected_genre, description, seed_regex)
SEED_SPECS = [
    # --- Fashion & Beauty ---
    ("skincare_routine", "Skincare Routine", "Fashion and Beauty",
     "Daily skincare routines, steps, products, and tips for healthy skin",
     r"\bskincare\s+routine\b|#skincareroutine\b"),
    ("sunscreen_spf", "Sunscreen & SPF", "Fashion and Beauty",
     "Sunscreen reviews, SPF protection, UV filters, and sunblock recommendations",
     r"\bsunscreens?\b|#sunscreen\b|\bspf\s*(?:30|50|40)\b"),
    ("acne_treatment", "Acne & Pimple Care", "Fashion and Beauty",
     "Acne treatment, pimple remedies, breakouts, and blackhead skincare",
     r"\bacne\b|#acne\b|\bpimples?\b|\bblackheads?\b"),
    ("hair_fall_growth", "Hair Fall & Hair Growth", "Fashion and Beauty",
     "Hair fall solutions, hair growth serums, thinning hair, and scalp health",
     r"\bhair\s*(?:fall|loss|growth)\b|\bregrow\s+hair\b"),
    ("shampoo_scalp_care", "Shampoo & Scalp Care", "Fashion and Beauty",
     "Shampoo reviews, dandruff control, hair wash routines, and scalp care",
     r"\bshampoos?\b|\bdandruff\b|\bscalp\s+care\b"),
    ("dermatologist_advice", "Dermatologist Advice", "Fashion and Beauty",
     "Board-certified dermatologist skincare advice, skin myth busting, and product reviews",
     r"\bdermatologist\b|#dermatologist\b"),
    ("korean_skincare", "Korean Skincare & K-Beauty", "Fashion and Beauty",
     "Korean skincare products, K-beauty trends, and glass skin routines",
     r"\bkorean\s+skincare\b|#koreanskincare\b|#kbeauty\b|\bglass\s+skin\b"),
    ("makeup_tutorial", "Makeup & Cosmetics", "Fashion and Beauty",
     "Makeup tutorials, foundation, concealer, eyeliner, blush, and cosmetic reviews",
     r"\bmakeup\b|#makeup\b"),
    ("face_serum", "Face Serums", "Fashion and Beauty",
     "Skincare serums, active serum reviews, and layering serum guides",
     r"\bserums?\b|#serum\b"),
    ("moisturizer", "Moisturizers & Creams", "Fashion and Beauty",
     "Facial moisturizers, hydrating creams, gel moisturizers, and barrier creams",
     r"\bmoisturiz(?:er|ers|ing)\b|\bmoisturiser\b|#moisturizer\b"),
    ("cleanser_face_wash", "Cleansers & Face Wash", "Fashion and Beauty",
     "Gentle face washes, foaming cleansers, oil cleansing, and double cleansing",
     r"\bcleansers?\b|\bface\s*wash\b|#cleanser\b"),
    ("toner_exfoliation", "Toners & Exfoliation", "Fashion and Beauty",
     "Facial toners, milky toners, chemical exfoliation, AHA and BHA skincare",
     r"\btoners?\b|#toner\b|\bexfoliat(?:e|ion|ing)\b"),
    ("retinol_tretinoin", "Retinol & Tretinoin", "Fashion and Beauty",
     "Retinol beginners guides, tretinoin routines, retinoids, and skin purging",
     r"\bretinol\b|\btretinoin\b|#retinol\b"),
    ("vitamin_c_niacinamide", "Vitamin C, Niacinamide & Actives", "Fashion and Beauty",
     "Vitamin C serum, niacinamide, salicylic acid, and hyaluronic acid skincare actives",
     r"\bvitamin\s*c\b|\bniacinamide\b|\bsalicylic\s*acid\b|\bhyaluronic\s*acid\b"),
    ("anti_aging_wrinkles", "Anti-Aging & Wrinkles", "Fashion and Beauty",
     "Anti-aging skincare, fine lines, wrinkles, collagen, and youthful skin care",
     r"\banti[\s-]*aging\b|\bwrinkles?\b|#antiaging\b"),
    ("pigmentation_dark_spots", "Pigmentation & Dark Spots", "Fashion and Beauty",
     "Hyperpigmentation, dark spots, melasma, acne marks, and skin brightening",
     r"\bpigmentation\b|\bdark\s*spots?\b|\bmelasma\b"),
    ("oily_acne_prone_skin", "Oily & Acne-Prone Skin", "Fashion and Beauty",
     "Skincare routines and products specifically for oily skin and clogged pores",
     r"\boily\s+skin\b|\bacne[\s-]*prone\s+skin\b"),
    ("dry_sensitive_skin", "Dry & Sensitive Skin", "Fashion and Beauty",
     "Skincare for dry skin, sensitive skin, eczema, and damaged skin barrier repair",
     r"\bdry\s+skin\b|\bsensitive\s+skin\b|\bskin\s+barrier\b"),
    ("lip_care_makeup", "Lip Care & Lip Balm", "Fashion and Beauty",
     "Lip balm, lip gloss, lip masks, chapped lips, and pigmented lip care",
     r"\blip\s*(?:balm|gloss|care|mask|oil|tint|stick|scrub)s?\b"),
    ("facial_laser_treatments", "Facials & Laser Skin Treatments", "Fashion and Beauty",
     "In-clinic laser treatments, chemical peels, microneedling, and facials",
     r"\blaser\s+(?:treatment|hair|removal|skin)\b|\bchemical\s+peel\b|\bmicroneedling\b"),
    ("body_care_shower", "Body Care & Shower Routine", "Fashion and Beauty",
     "Shower routines, body wash, body lotion, exfoliating scrubs, and body care",
     r"#bodycare\b|\bbody\s*care\b|\bbody\s*wash\b|\bshower\s+routine\b"),
    ("grwm_self_care", "GRWM & Self-Care", "Fashion and Beauty",
     "Get ready with me GRWM vlogs, morning and night self-care routines",
     r"\bgrwm\b|#grwm\b|\bget\s+ready\s+with\s+me\b"),
    ("beard_grooming", "Beard & Men's Grooming", "Fashion and Beauty",
     "Men's grooming, beard growth, beard care, hair styling, and shaving tips",
     r"\bbeard\s*(?:growth|oil|care|trim|style)?\b|#beard\b"),
    ("asmr_skincare", "ASMR Skincare & Relaxing", "Fashion and Beauty",
     "ASMR skincare, relaxing sounds, tapping, whispering, and calming routines",
     r"\basmr\b|#asmr\b"),
    ("mens_street_fashion", "Men's Fashion & Streetwear", "fashion_style",
     "Men's outfits, streetwear fashion, styling tips, and everyday clothing looks",
     r"\bstreet\s*(?:style|wear|fashion)\b|\bmen'?s\s+fashion\b"),

    # --- Tech & Gaming ---
    ("pc_build_hardware", "PC Build & Gaming PC", "Tech and Gaming",
     "Custom gaming PC builds, PC components, hardware assembly, and budget PC guides",
     r"#pcbuild\b|\bpc\s+build\b|\bgaming\s+pc\b|\bbuild\s+a\s+pc\b"),
    ("gaming_setup", "Gaming & Desk Setup", "Tech and Gaming",
     "Gaming room tours, desk setup transformations, RGB setups, and workspace gear",
     r"\bgaming\s+setup\b|\bdesk\s+setup\b"),
    ("bgmi_gameplay", "BGMI Gameplay", "Tech and Gaming",
     "Battlegrounds Mobile India BGMI gameplay, clutches, sensitivity, and FPS tests",
     r"\bbgmi\b|#bgmi\b"),
    ("pubg_mobile", "PUBG Mobile Gameplay", "Tech and Gaming",
     "PUBG Mobile gameplay, highlights, solo vs squad, and PUBG updates",
     r"\bpubg\b|#pubg\b|\bpubgmobile\b"),
    ("free_fire_gameplay", "Free Fire Gameplay", "Tech and Gaming",
     "Garena Free Fire gameplay, headshots, rank push, and Free Fire Max",
     r"\bfree\s*fire\b|#freefire\b"),
    ("gta_gameplay", "GTA 5 & GTA 6", "Tech and Gaming",
     "Grand Theft Auto GTA 5 gameplay, mods, stunts, and GTA 6 news",
     r"\bgta\s*(?:5|6|v|vi|online)?\b|#gta\w*\b"),
    ("minecraft", "Minecraft", "Tech and Gaming",
     "Minecraft survival, builds, mods, SMP servers, and gameplay challenges",
     r"\bminecraft\b|#minecraft\b"),
    ("roblox", "Roblox", "Tech and Gaming",
     "Roblox gameplay, Brookhaven, obby challenges, Blox Fruits, and updates",
     r"\broblox\b|#roblox\b"),
    ("valorant", "Valorant", "Tech and Gaming",
     "Valorant gameplay, agent guides, ranked clutches, skins, and esports",
     r"\bvalorant\b|#valorant\b"),
    ("granny_horror_game", "Granny Horror Game", "Tech and Gaming",
     "Granny chapter escape gameplay, mobile horror escape challenges, and endings",
     r"\bgranny\s*(?:chapter|game|escape|horror|mod|remake)?\b|#granny\b"),
    ("simulator_games", "Simulator Games", "Tech and Gaming",
     "Driving, truck, farming, supermarket, and life simulator video games",
     r"\bsimulator\s*(?:game|gameplay|2024|2025|2026)?\b|#simulator\b"),
    ("horror_games", "Horror Video Games", "Tech and Gaming",
     "Scary horror video game playthroughs, indie horror games, and jumpscares",
     r"\bhorror\s+game\w*\b|#horrorgaming\b|\bscary\s+game\b"),
    ("ps5_playstation", "PlayStation & PS5", "Tech and Gaming",
     "Sony PlayStation 5 console, PS5 Pro, PS4 games, controllers, and reviews",
     r"\bps5\b|#ps5\b|\bplaystation\s*(?:5|4)?\b"),
    ("xbox_gaming", "Xbox & Game Pass", "Tech and Gaming",
     "Microsoft Xbox Series X/S consoles, Game Pass titles, and Xbox news",
     r"\bxbox\b|#xbox\b"),
    ("nintendo_switch", "Nintendo Switch Gaming", "Tech and Gaming",
     "Nintendo Switch 2, Mario, Zelda, Pokemon, and Nintendo Direct gaming news",
     r"\bnintendo\b|#nintendo\b"),
    ("iphone_reviews", "iPhone Reviews & Tips", "Tech and Gaming",
     "Apple iPhone reviews, camera tests, iPhone 15 16 17 comparisons, and iOS tips",
     r"\biphone\s*(?:1[1-9]|pro|max|plus|mini|se|review|camera|vs)?\b|#iphone\b"),
    ("samsung_galaxy", "Samsung Galaxy Phones", "Tech and Gaming",
     "Samsung Galaxy S24 S25 Ultra, Galaxy Z Fold, Flip, and One UI reviews",
     r"\bsamsung\s+galaxy\b|\bgalaxy\s+(?:s2[0-9]|z\s*fold|z\s*flip|a\d{2}|m\d{2})\b"),
    ("iqoo_smartphones", "iQOO Gaming Phones", "Tech and Gaming",
     "iQOO smartphone reviews, Neo and Z series gaming tests, and comparisons",
     r"\biqoo\b|#iqoo\b"),
    ("realme_vivo_smartphones", "Realme & Vivo Phones", "Tech and Gaming",
     "Realme and Vivo smartphone unboxings, camera tests, and India launch reviews",
     r"\brealme\b|\bvivo\s+(?:v|x|t|y)\d+\b"),
    ("apple_macbook_ipad", "MacBook, iPad & Apple Ecosystem", "Tech and Gaming",
     "Apple MacBook laptops, iPad tablets, AirPods, Apple Watch, and macOS reviews",
     r"\bmacbook\b|\bipad\b|\bairpods\b|\bapple\s+watch\b"),
    ("nvidia_rtx_gpu", "NVIDIA RTX & Graphics Cards", "Tech and Gaming",
     "NVIDIA GeForce RTX graphics cards, GPU benchmarks, DLSS, and frame-rate tests",
     r"\brtx\s*\d{3,4}\b|\bnvidia\b|\bgraphics\s+card\b"),
    ("amd_ryzen_cpu", "AMD Ryzen Processors & GPUs", "Tech and Gaming",
     "AMD Ryzen CPU benchmarks, Radeon GPUs, X3D gaming processors, and reviews",
     r"\bryzen\b|\bamd\s+(?:radeon|rx|cpu|ryzen)\b"),
    ("intel_cpu", "Intel Core Processors", "Tech and Gaming",
     "Intel Core i5 i7 i9 Ultra processors, CPU benchmarks, and Intel Arc GPUs",
     r"\bintel\s+(?:core|ultra|arc|cpu|i[3579])\b|\bcore\s+i[3579]\b"),
    ("laptops_notebooks", "Laptops & Gaming Laptops", "Tech and Gaming",
     "Laptop reviews, best student and gaming laptops, benchmarks, and buying guides",
     r"\blaptops?\b|#laptop\b"),
    ("gaming_keyboards", "Mechanical Keyboards & Mice", "Tech and Gaming",
     "Mechanical keyboards, custom keycaps, gaming mice, and typing sound tests",
     r"\b(?:mechanical|gaming|wireless)\s+keyboard\b|\bkeyboards?\b"),
    ("gaming_monitors", "Monitors & Displays", "Tech and Gaming",
     "OLED and 144Hz gaming monitors, 4K displays, color accuracy, and monitor reviews",
     r"\b(?:gaming|oled|4k|ultrawide)?\s*monitors?\b"),
    ("wireless_headphones_headsets", "Headphones, Headsets & Earbuds", "Tech and Gaming",
     "Wireless headphones, gaming headsets, ANC earbuds, earphones, and audio reviews",
     r"\bheadphones?\b|\bheadsets?\b|\bearbuds?\b|\bearphones?\b"),
    ("video_editing_software", "Video Editing & Filmmaking Tech", "Tech and Gaming",
     "Video editing tutorials, Premiere Pro, DaVinci Resolve, CapCut, and color grading",
     r"\bvideo\s+editing\b|\bpremiere\s+pro\b|\bdavinci\s+resolve\b|\bcapcut\b"),
    ("pc_ram_ssd_upgrade", "PC RAM, SSD & Hardware Upgrades", "Tech and Gaming",
     "DDR4 DDR5 RAM upgrades, NVMe SSD storage speeds, and PC hardware upgrade guides",
     r"\bddr[45]\b|\bnvme\b|\bssd\b|\b\d+\s*gb\s+ram\b"),
    ("android_smartphones", "Android Smartphones & Tech", "Tech and Gaming",
     "Android smartphone reviews, OnePlus, Pixel, Xiaomi, and Android OS features",
     r"\bandroid\s+(?:phone|smartphone|auto|1[456]|tv)\b|\bsmartphones?\b|\boneplus\b|\bgoogle\s+pixel\b"),

    # --- Political & Current Affairs ---
    ("trump_us_politics", "Donald Trump & US Politics", "Political & Current Affairs",
     "Donald Trump speeches, White House actions, US presidential politics, and news",
     r"\bdonald\s+trump\b|\btrump\b"),
    ("biden_democrats", "Biden & Democratic Party", "Political & Current Affairs",
     "Joe Biden, Kamala Harris, Barack Obama, and US Democratic Party news",
     r"\bbiden\b|\bdemocrats?\b|\bkamala\b"),
    ("republicans_maga", "Republicans & MAGA", "Political & Current Affairs",
     "US Republican Party, GOP lawmakers, MAGA movement, and conservative politics",
     r"\brepublicans?\b|\bmaga\b|\bgop\b"),
    ("white_house_congress", "White House, Senate & Congress", "Political & Current Affairs",
     "US Congress bills, Senate hearings, House votes, and White House briefings",
     r"\bwhite\s+house\b|\bcongress\b|\bsenate\b"),
    ("elections_voting", "Elections & Campaigns", "Political & Current Affairs",
     "National and state elections, polling, election results, debates, and voting",
     r"\belections?\b|#election\b"),
    ("iran_conflict_news", "Iran & Middle East Geopolitics", "Political & Current Affairs",
     "Iran foreign policy, Middle East tensions, sanctions, strikes, and diplomacy",
     r"\biran\b|#iran\b"),
    ("israel_gaza_news", "Israel & Gaza News", "Political & Current Affairs",
     "Israel, Gaza conflict, Middle East ceasefires, diplomacy, and news updates",
     r"\bisrael\b|\bgaza\b|\bpalestine\b"),
    ("russia_ukraine_war", "Russia-Ukraine War", "Political & Current Affairs",
     "Russia and Ukraine war updates, Putin, NATO, frontlines, and peace talks",
     r"\brussia\b|\bukraine\b|\bputin\b"),
    ("elon_musk_news", "Elon Musk, SpaceX & DOGE", "Political & Current Affairs",
     "Elon Musk news, SpaceX rockets, X platform, AI statements, and politics",
     r"\belon\s+musk\b|\bspacex\b"),
    ("us_courts_legal", "Courts, Trials & FBI", "Political & Current Affairs",
     "Supreme Court rulings, federal judges, lawsuits, DOJ, and FBI investigations",
     r"\bsupreme\s+court\b|\bfbi\b|\bindictment\b|\blawsuit\b"),
    ("economy_inflation_markets", "Economy, Inflation & Tariffs", "Political & Current Affairs",
     "Economic news, inflation, tariffs, stock market crashes, interest rates, and jobs",
     r"\beconomy\b|\binflation\b|\btariffs?\b|\bstock\s+market\b|\brecession\b"),
    ("indian_politics", "Indian Politics & Governance", "Political & Current Affairs",
     "Indian politics, PM Modi, Rahul Gandhi, BJP, Indian Congress, and Parliament",
     r"\bpm\s+modi\b|\bmodi\b|\brahul\s+gandhi\b|\bbjp\b"),
    ("military_defense", "Military & Defense News", "Political & Current Affairs",
     "Armed forces, fighter jets, naval fleets, nuclear weapons, and defense updates",
     r"\bmilitary\b|\bnuclear\b|\bfighter\s+jet\b|\bmissiles?\b"),
    ("us_news_media", "TV News & Media Debate", "Political & Current Affairs",
     "Cable news debates on Fox News, CNN, MSNBC, press conferences, and anchors",
     r"\bfox\s+news\b|\bcnn\b|\bmsnbc\b|\bpress\s+conference\b"),
    ("immigration_border", "Immigration & Border Policy", "Political & Current Affairs",
     "Border security, immigration policy, deportations, asylum, and visa news",
     r"\bimmigration\b|\billegal\s+immigrants?\b|\bborder\s+(?:wall|patrol|crisis|security)\b"),
    ("china_global_trade", "China & Global Trade", "Political & Current Affairs",
     "China geopolitics, US-China trade war, manufacturing, Xi Jinping, and global supply",
     r"\bchina\b|\bxi\s+jinping\b|\btrade\s+war\b"),

    # --- Automotives, EV & Vehicles ---
    ("tesla_cybertruck", "Tesla & Cybertruck", "Automotives, EV & Vehicles",
     "Tesla Model 3, Model Y, Cybertruck, Autopilot, FSD, and Tesla company news",
     r"\btesla\b|\bcybertruck\b"),
    ("electric_vehicles_ev", "Electric Vehicles (EV)", "Automotives, EV & Vehicles",
     "Electric car and EV SUV reviews, battery range tests, and new EV launches",
     r"\belectric\s+(?:car|cars|vehicle|vehicles|suv|truck|scooter|bike)s?\b|\bev\s+(?:review|range|car|suv|launch)\b"),
    ("ev_charging_stations", "EV Charging & Hybrids", "Automotives, EV & Vehicles",
     "EV charging stations, Superchargers, fast charging tests, and plug-in hybrid cars",
     r"\bhybrid\s+(?:car|suv|truck)?\b|\bev\s+charg\w*\b|\bsupercharg\w*\b|\bcharging\s+station\b"),
    ("suv_offroad_reviews", "SUVs & Off-Roading", "Automotives, EV & Vehicles",
     "SUV reviews, 4x4 off-road driving tests, Land Cruiser, Jeep, Thar, and crossovers",
     r"\bsuvs?\b|\boff[\s-]*road\w*\b|\b4x4\b"),
    ("pickup_trucks", "Pickup Trucks & Towing", "Automotives, EV & Vehicles",
     "Pickup truck reviews, Ford F-150, Tacoma, Ram 1500, towing capacity, and beds",
     r"\bpickup\s+trucks?\b|\bf-?150\b|\btacoma\b|\btrucks?\s+review\b"),
    ("motorcycles_bikes", "Motorcycles & Superbikes", "Automotives, EV & Vehicles",
     "Motorcycle reviews, sportbikes, riding vlogs, exhaust notes, and touring bikes",
     r"\bmotorcycles?\b|\bsuperbikes?\b|\bbike\s+review\b|\bride\s+review\b"),
    ("royal_enfield", "Royal Enfield Bikes", "Automotives, EV & Vehicles",
     "Royal Enfield Himalayan, Hunter 350, Classic 350, Continental GT 650, and rides",
     r"\broyal\s+enfield\b|\bhimalayan\s+450\b|\bhunter\s+350\b|\bgt\s*650\b"),
    ("japanese_cars", "Toyota, Honda & Nissan Cars", "Automotives, EV & Vehicles",
     "Toyota, Lexus, Honda, Mazda, Subaru, and Nissan car reviews and reliability",
     r"\btoyota\b|\bhonda\b|\bnissan\b|\blexus\b"),
    ("luxury_german_cars", "BMW, Mercedes, Audi & Porsche", "Automotives, EV & Vehicles",
     "BMW, Mercedes-Benz, Audi, and Porsche luxury car reviews and test drives",
     r"\bbmw\b|\bmercedes\b|\baudi\b|\bporsche\b"),
    ("supercars_ferrari_lambo", "Supercars & Hypercars", "Automotives, EV & Vehicles",
     "Ferrari, Lamborghini, McLaren, Bugatti, and exotic supercar drives and sound",
     r"\bsupercars?\b|\blamborghini\b|\bferrari\b|\bmclaren\b"),
    ("indian_cars_tata_hyundai", "Tata, Mahindra, Hyundai & Kia", "Automotives, EV & Vehicles",
     "Indian car market reviews including Tata, Mahindra, Hyundai Creta, and Kia cars",
     r"\btata\s+(?:motors|nexon|harrier|safari|punch|curvv|ev)\b|\bmahindra\b|\bhyundai\b|\bkia\b|\bcreta\b"),
    ("ford_vehicles", "Ford Cars & Mustang", "Automotives, EV & Vehicles",
     "Ford Mustang, Bronco, Raptor, F-150, and Ford car reviews",
     r"\bford\b|\bmustang\b|\bbronco\b"),
    ("car_reviews_driving", "Car Reviews & First Drives", "Automotives, EV & Vehicles",
     "New car walkarounds, interior tours, test drives, and automotive buyer reviews",
     r"\bcar\s+(?:review|walkaround|test|delivery|interior)\b|\bfirst\s+drive\b"),

    # --- Sports ---
    ("cricket_matches", "Cricket News & Analysis", "sports",
     "International cricket matches, Virat Kohli, Rohit Sharma, T20, ODI, and Test cricket",
     r"\bcricket\b|#cricket\b|\bvirat\s+kohli\b|\brohit\s+sharma\b"),
    ("ipl_cricket", "IPL Cricket", "sports",
     "Indian Premier League IPL matches, teams, auctions, RCB, CSK, MI, and highlights",
     r"\bipl\b|#ipl\b"),
    ("football_soccer", "Football & Soccer", "sports",
     "Association football and soccer matches, goals, eFootball, Champions League, and Messi/Ronaldo",
     r"\bsoccer\b|\befootball\b|\bchampions\s+league\b|\bpremier\s+league\b|\bfootball\s+(?:match|goal|highlights|skills)\b"),
    ("nfl_football", "NFL American Football", "sports",
     "NFL games, Raiders, quarterbacks, touchdowns, draft picks, and NFL highlights",
     r"\bnfl\b|#nfl\b|\btouchdown\b"),
    ("nhl_hockey", "NHL Ice Hockey", "sports",
     "NHL ice hockey games, goals, saves, playoffs, and full game highlights",
     r"\bnhl\b|#nhl\b|\bice\s+hockey\b"),
    ("sports_highlights", "Sports Game Highlights", "sports",
     "Match highlights, best moments, top plays, game-winners, and recaps",
     r"\bhighlights?\b|#highlights\b"),
    ("championship_world_cup", "Championships & World Cup", "sports",
     "World Cup tournaments, finals, trophies, championships, and league standings",
     r"\bworld\s+cup\b|\bchampionship\b|\bsemi[\s-]*final\b"),
    ("sports_training_coaching", "Athletic Training & Drills", "sports",
     "Sports coaching, footwork drills, shooting practice, and athlete training sessions",
     r"\b(?:football|soccer|cricket|basketball|speed|agility)\s+(?:training|drills?|practice)\b"),

    # --- Home Improvement, DIY & Gardening ---
    ("home_gardening", "Home Gardening & Vegetable Garden", "Home Improvement, DIY & Gardening",
     "Growing vegetables, backyard gardening, soil, compost, and garden tours",
     r"\bgardening\b|#gardening\b|\bvegetable\s+garden\b|\bbackyard\s+garden\b"),
    ("indoor_plants_flowers", "Plants, Flowers & Seeds", "Home Improvement, DIY & Gardening",
     "Growing houseplants, flowering plants, seed starting, plant care, and nurseries",
     r"\bhouseplants?\b|\bplant\s+care\b|\bflower\s+plants?\b|\bgrow(?:ing)?\s+from\s+seed\b"),
    ("terrace_balcony_garden", "Terrace & Balcony Gardening", "Home Improvement, DIY & Gardening",
     "Rooftop terrace gardens, balcony plant setups, pot gardening, and urban harvests",
     r"\bterrace\s+garden\w*\b|\bbalcony\s+garden\w*\b"),
    ("kitchen_interior_design", "Kitchen & Home Interior Design", "Home Improvement, DIY & Gardening",
     "Home renovations, kitchen makeovers, interior design tours, and room decor",
     r"\binterior\s+design\b|\bkitchen\s+(?:tour|design|makeover|remodel|renovation)\b|\bhome\s+decor\b"),
    ("woodworking_diy_crafts", "Woodworking & DIY Projects", "Home Improvement, DIY & Gardening",
     "DIY woodworking builds, workshop projects, home tools, and handmade crafts",
     r"\bwoodworking\b|\bdiy\s+(?:project|build|wood|craft|furniture|tools?)\b"),

    # --- Photography & Filmmaking ---
    ("camera_gear_reviews", "Camera Gear & Reviews", "Photography & Filmmaking",
     "Mirrorless camera reviews, Sony A7, Canon, Nikon, Fujifilm, and camera tests",
     r"\bcamera\s+(?:review|test|comparison|gear|settings|setup)\b|\bmirrorless\s+camera\b"),
    ("photography_tips", "Photography Tips & Tutorials", "Photography & Filmmaking",
     "Portrait, landscape, street photography tutorials, lighting, and composition tips",
     r"\bphotography\b|#photography\b"),
    ("camera_lenses_sony", "Camera Lenses & Optics", "Photography & Filmmaking",
     "Camera lens reviews, 35mm 50mm 85mm prime and zoom lenses for Sony, Canon, Nikon",
     r"\b(?:camera|zoom|prime|sony|canon|nikon|sigma|tamron)\s+lens\w*\b|\blens\s+review\b"),
    ("wedding_filmmaking", "Wedding Photography & Filmmaking", "Photography & Filmmaking",
     "Wedding shoots, bridal photography, cinematic filmmaking, and camera movements",
     r"\bwedding\s+(?:photo\w*|film\w*|shoot|cinema\w*)\b|\bfilmmaking\b"),

    # --- Cooking, Food & Nutrition ---
    ("cooking_recipes", "Cooking & Easy Recipes", "cooking_food",
     "Home cooking recipes, pasta, curry, desserts, baking, and step-by-step dishes",
     r"\brecipes?\b|#recipe\b|\beasy\s+cooking\b"),
    ("high_protein_meals", "High-Protein Meals & Nutrition", "cooking_food",
     "High-protein recipes, macros, calorie-friendly meals, whey protein, and meal prep",
     r"\bhigh[\s-]*protein\b|\bwhey\s+protein\b|\bmeal\s+prep\b|\bg\s+protein\b"),
    ("street_food_dining", "Food Reviews & Street Food", "cooking_food",
     "Restaurant reviews, street food tastings, viral snacks, and food vlogs",
     r"\bstreet\s+food\b|\bfood\s+review\b|\btaste\s+test\b"),

    # --- Fitness ---
    ("gym_workouts", "Gym & Home Workouts", "fitness",
     "Strength training, home workout routines, abs, chest, legs, and gym exercises",
     r"\b(?:home|full\s*body|abs?|leg|arm|chest|morning|hiit)\s+workouts?\b|\bworkout\s+routine\b"),
    ("weight_loss_fat_loss", "Weight Loss & Fitness", "fitness",
     "Fat loss routines, weight loss tips, calorie deficit, and body transformations",
     r"\bweight\s+loss\b|\bfat\s+loss\b|\bbody\s+transformation\b"),

    # --- Travel ---
    ("travel_destinations", "Travel Vlogs & Destinations", "travel",
     "Travel vlogs, international trips, vacation itineraries, hotels, and destinations",
     r"\btravel\s+(?:vlog|guide|tips|itinerary|diary)\b|#travelvlog\b"),

    # --- Broad High-Volume Umbrella Topics ---
    ("skincare_general", "Skincare & Skin Health (General)", "Fashion and Beauty",
     "General skincare advice, healthy glowing skin, skin tips, and beauty routines",
     r"#skincare\b|\bskincare\b|\bskin\s+care\b"),
    ("hair_styling_care", "Hair Care & Styling (General)", "Fashion and Beauty",
     "Hair care tips, hairstyles, hair treatments, frizz control, and hair health",
     r"#haircare\b|\bhair\s*care\b|\bhair\s*styl\w*\b"),
    ("beauty_products_reviews", "Beauty & Cosmetics Reviews (General)", "Fashion and Beauty",
     "Beauty product reviews, affordable beauty finds, cosmetics hauls, and favorites",
     r"#beauty\b|\bbeauty\s+(?:tips|products?|haul|review|routine|finds)\b"),
    ("daily_vlogs_lifestyle", "Daily Vlogs & Lifestyle", "Fashion and Beauty",
     "Daily life vlogs, mini vlogs, day in my life, morning and night routines, and lifestyle",
     r"\bdaily\s+vlog\b|\bmini\s*vlog\b|#minivlog\b|\bday\s+in\s+(?:my|the)\s+life\b"),
    ("gaming_gameplay_general", "Gaming & Gameplay (General)", "Tech and Gaming",
     "Video game gameplay, let's play sessions, gaming moments, challenges, and streams",
     r"#gaming\b|\bgameplay\b|\bgaming\s+video\b"),
    ("mobile_gaming_general", "Mobile Gaming & FPS Esports", "Tech and Gaming",
     "Mobile gaming matches, FPS gunfights, solo vs squad clutches, esports, and gaming tests",
     r"\bmobile\s+gam\w*\b|\bsolo\s+vs\s+squad\b|\bfps\s+game\b|\besports\b"),
    ("tech_reviews_gadgets", "Tech Reviews & Gadgets (General)", "Tech and Gaming",
     "Consumer tech reviews, new gadgets, unboxings, tech tips, and accessories",
     r"\btech\s+(?:review|tips|news|gadgets?)\b|\bgadgets?\s+review\b|\bunboxing\b"),
    ("smartphones_general", "Smartphones & Phone Reviews (General)", "Tech and Gaming",
     "Smartphone comparisons, camera tests, battery tests, and best budget phone reviews",
     r"\bphone\s+review\b|\bbest\s+phones?\s+under\b|\bcamera\s+test\b|\bbattery\s+test\b"),
    ("pc_gaming_hardware", "PC Gaming & Hardware (General)", "Tech and Gaming",
     "PC gaming performance, hardware benchmarks, FPS tests, and computer components",
     r"\bpc\s+gaming\b|\bgaming\s+benchmarks?\b|\bfps\s+test\b"),
    ("cars_automotive_general", "Cars & Automotive News (General)", "Automotives, EV & Vehicles",
     "Cars, automotive reviews, new car launches, comparisons, and car driving content",
     r"#automobile\w*\b|\bnew\s+car\b|\bcar\s+launch\b|\bcars\s+review\b"),
    ("bikes_riding_vlogs", "Bikes, Scooters & Motovlogs", "Automotives, EV & Vehicles",
     "Motorcycle riding vlogs, bike trips, scooters, street riding, and biker stories",
     r"\bmotovlog\b|#motovlog\b|\bbike\s+ride\b|\bmotorcycle\s+ride\b"),
    ("world_news_geopolitics", "World News & Geopolitics", "Political & Current Affairs",
     "International affairs, geopolitics, foreign policy, diplomacy, and global news analysis",
     r"\bgeopolitics\b|\bworld\s+news\b|\bforeign\s+policy\b|\bglobal\s+conflict\b"),
    ("breaking_news_updates", "Breaking News & Current Affairs", "Political & Current Affairs",
     "Breaking news updates, latest headlines, major events, and current affairs commentary",
     r"\bbreaking\s+news\b|\bbreaking:\b|\blatest\s+news\b|\bnews\s+update\b"),
    ("us_politics_general", "US Politics & Government (General)", "Political & Current Affairs",
     "American politics, US government policy, politicians, speeches, and political debate",
     r"\bus\s+politics\b|\bamerican\s+politics\b|\bsenator\b|\bgovernor\b"),
    ("sports_news_action", "Sports News & Action (General)", "sports",
     "Sports action, match recaps, dramatic plays, athlete news, and viral sports moments",
     r"#sports\b|\bsports\s+news\b|\bmatch\s+recap\b|\btop\s+plays\b"),
    ("cricket_general_shorts", "Cricket Moments, Batting & Bowling", "sports",
     "Cricket batting, bowling, sixes, wickets, run chases, and iconic cricket moments",
     r"\bbatting\b|\bbowling\b|\bwickets?\b|\bsixes\b|\bcentury\b"),
    ("home_diy_crafts", "DIY Crafts & Home Hacks", "Home Improvement, DIY & Gardening",
     "DIY craft projects, creative home hacks, handmade ideas, and easy craft tutorials",
     r"\bdiy\s+(?:crafts?|hacks?|ideas?)\b|\bcraft\s+ideas\b|\bhandmade\b"),
    ("food_cooking_general", "Food, Meals & Cooking (General)", "cooking_food",
     "Delicious food, everyday home cooking, meal ideas, Indian food, and tasty snacks",
     r"\bhome\s+cooking\b|\bindian\s+food\b|#foodie\b|#cooking\b"),
    ("funny_comedy_memes", "Comedy, Funny Moments & Memes", "fashion_style",
     "Funny moments, comedy skits, hilarious reactions, relatable memes, and humor",
     r"\bfunny\s+(?:moments?|video|shorts?)\b|\bcomedy\b|#comedy\b|#memes\b"),
    ("family_friends_life", "Family, Friends & Relatable Life", "fashion_style",
     "Everyday family stories, mom and dad moments, friends, and relatable life skits",
     r"\bfamily\s+vlog\b|\brelatable\b|#relatable\b"),
]


def _is_clean_example(title: str) -> bool:
    t = title.strip()
    return 20 <= len(t) <= 120 and t.count("#") <= 3 and "http://" not in t and "https://" not in t


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage_seeds() -> None:
    if not TRAIN_PATH.exists():
        raise FileNotFoundError(f"Missing {TRAIN_PATH}")
    compiled = [(s[0], s[1], s[2], s[3], re.compile(s[4], re.IGNORECASE)) for s in SEED_SPECS]
    rng = random.Random(SEED)
    pool: dict[str, dict[str, list[tuple[str, str, str]]]] = defaultdict(lambda: defaultdict(list))
    with open(TRAIN_PATH, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            ttl = (row["title"] or "").strip()
            if not _is_clean_example(ttl):
                continue
            cid, vid, genre, tl = row["channel_id"], row["video_id"], row["Genre"], ttl.lower()
            for slug, _l, _g, _d, rx in compiled:
                existing = pool[slug].get(cid)
                if (existing is None or len(existing) < 3) and rx.search(tl):
                    pool[slug][cid].append((vid, genre, ttl))

    topics, skipped = [], []
    for slug, label, exp_g, desc, pat in SEED_SPECS:
        ch_map = pool[slug]
        if len(ch_map) < MIN_SEED_CREATORS:
            skipped.append({"slug": slug, "creators": len(ch_map)})
            continue
        cids = sorted(ch_map.keys())
        rng.shuffle(cids)
        examples = [
            {"video_id": v, "channel_id": c, "genre": g, "title": t}
            for c in cids[:MAX_EXAMPLES]
            for v, g, t in [rng.choice(ch_map[c])]
        ]
        topics.append({
            "slug": slug,
            "label": label,
            "expected_genre": exp_g,
            "description": desc,
            "seed_query_for_train_examples_only": pat,
            "seed_pool_creators": len(ch_map),
            "examples": examples,
        })

    topics.sort(key=lambda r: (r["expected_genre"], r["slug"]))
    for idx, r in enumerate(topics, start=1):
        r["topic_id"] = f"t_{idx:03d}"

    payload = {
        "source_split": "train_seen.csv (2024-01-01 to 2026-08-06 UTC ONLY)",
        "random_seed": SEED,
        "topic_count": len(topics),
        "skipped": skipped,
        "topics": topics,
    }
    SEEDS_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[seeds] kept={len(topics)} skipped={len(skipped)} sha256={_sha256(SEEDS_PATH)}")


def stage_prototypes() -> None:
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(MODEL_ID, revision=MODEL_REV, device=device)

    topics = json.loads(SEEDS_PATH.read_text(encoding="utf-8"))["topics"]
    all_texts, spans = [], []
    for t in topics:
        s = len(all_texts)
        all_texts.append(f"{t['label']}: {t['description']}")
        all_texts.extend(ex["title"] for ex in t["examples"])
        spans.append((s, len(all_texts)))

    t0 = time.perf_counter()
    with torch.inference_mode():
        embs = model.encode(all_texts, batch_size=128, convert_to_numpy=True,
                            normalize_embeddings=True, show_progress_bar=False).astype(np.float32)

    protos = []
    for s, e in spans:
        d_vec = embs[s]
        ex_m = embs[s + 1:e].mean(axis=0)
        ex_m /= np.linalg.norm(ex_m) + 1e-12
        v = 0.35 * d_vec + 0.65 * ex_m
        v /= np.linalg.norm(v) + 1e-12
        protos.append(v)

    mat = np.vstack(protos).astype(np.float32)
    np.save(PROTO_PATH, mat)
    print(f"[prototypes] shape={mat.shape} sec={time.perf_counter()-t0:.2f}s device={device} sha256={_sha256(PROTO_PATH)}")


def stage_tune() -> None:
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    topics = json.loads(SEEDS_PATH.read_text(encoding="utf-8"))["topics"]
    proto_mat = np.load(PROTO_PATH).astype(np.float32)

    t0_date = datetime(2024, 1, 1)
    titles, c_list, g_list, w_list, na_list = [], [], [], [], []
    c_vocab, g_vocab, g_names = {}, {}, []
    with open(TRAIN_PATH, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            ttl = row["title"] or ""
            cid, gn, ds = row["channel_id"], row["Genre"], row["published_at_utc"]
            c_list.append(c_vocab.setdefault(cid, len(c_vocab)))
            if gn not in g_vocab:
                g_vocab[gn] = len(g_names)
                g_names.append(gn)
            g_list.append(g_vocab[gn])
            w_list.append((datetime(int(ds[0:4]), int(ds[5:7]), int(ds[8:10])) - t0_date).days // 56)
            na_list.append(any(ord(ch) > 127 for ch in ttl))
            titles.append(ttl)

    n_rows = len(titles)
    creator_ids = np.array(c_list, dtype=np.int32)
    genre_ids = np.array(g_list, dtype=np.int16)
    win_ids = np.array(w_list, dtype=np.int16)
    na_mask = np.array(na_list, dtype=bool)

    model = SentenceTransformer(MODEL_ID, revision=MODEL_REV, device=device)
    proto_t = torch.from_numpy(proto_mat.T).to(device=device, dtype=torch.float32)
    sims = np.empty((n_rows, len(topics)), dtype=np.float16)

    t0 = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, n_rows, CHUNK_SIZE):
            end = min(start + CHUNK_SIZE, n_rows)
            embs = model.encode(titles[start:end], batch_size=ENCODE_BATCH, convert_to_tensor=True,
                                normalize_embeddings=True, show_progress_bar=False)
            sims[start:end] = torch.matmul(embs.float(), proto_t).cpu().numpy().astype(np.float16)
    print(f"[tune] encoded {n_rows:,} rows in {time.perf_counter()-t0:.1f}s")

    def stats(mask: np.ndarray) -> dict:
        idxs = np.nonzero(mask)[0]
        nv = int(idxs.size)
        if nv == 0:
            return {"n_vids": 0, "n_creators": 0, "max_share": 1.0, "active_wins": 0, "genre": "", "genre_share": 0.0, "na": 0}
        _, cc = np.unique(creator_ids[idxs], return_counts=True)
        vw = win_ids[idxs]
        vw = vw[(vw >= 0) & (vw < FULL_WINDOWS)]
        gc = np.bincount(genre_ids[idxs], minlength=len(g_names))
        tg = int(gc.argmax())
        return {
            "n_vids": nv,
            "n_creators": int(cc.size),
            "max_share": float(cc.max() / nv),
            "active_wins": int((np.bincount(vw, minlength=FULL_WINDOWS) >= MIN_POSTS_PER_WIN).sum()),
            "genre": g_names[tg],
            "genre_share": float(gc[tg] / nv),
            "na": int(na_mask[idxs].sum()),
            "mean_sim": float(sims[idxs, ti].astype(np.float32).mean()),
        }

    kept = []
    matched_any = np.zeros(n_rows, dtype=bool)
    for ti, t in enumerate(topics):
        col = sims[:, ti]
        for thr in CAND_THRESHOLDS:
            mask = col >= thr
            st = stats(mask)
            if st["n_creators"] >= MIN_CREATORS and st["max_share"] <= MAX_CREATOR_SHARE and st["active_wins"] >= MIN_ACTIVE_WINDOWS:
                matched_any |= mask
                kept.append({
                    "slug": t["slug"],
                    "label": t["label"],
                    "genre": st["genre"],
                    "genre_share": round(st["genre_share"], 4),
                    "threshold": round(float(thr), 2),
                    "train_video_count": st["n_vids"],
                    "train_creator_count": st["n_creators"],
                    "max_creator_share": round(st["max_share"], 4),
                    "active_full_windows_of_16": st["active_wins"],
                    "non_ascii_matched": st["na"],
                    "mean_sim": round(st["mean_sim"], 4),
                    "proto_row_index": ti,
                    "how_decided": "multilingual_embedding_cosine_threshold",
                    "description": t["description"],
                })
                break

    kept.sort(key=lambda r: (r["genre"], -r["train_video_count"], r["slug"]))
    fields = [
        "topic_id", "slug", "label", "genre", "genre_share", "threshold",
        "train_video_count", "train_creator_count", "max_creator_share",
        "active_full_windows_of_16", "non_ascii_matched", "mean_sim",
        "proto_row_index", "how_decided", "description",
    ]
    with open(TOPICS_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for idx, r in enumerate(kept, start=1):
            r["topic_id"] = f"t_{idx:03d}"
            w.writerow(r)

    print(
        f"[tune] kept={len(kept)}/{len(topics)} cov={100*matched_any.mean():.2f}% "
        f"na_cov={100*(matched_any & na_mask).sum()/na_mask.sum():.2f}% sha256={_sha256(TOPICS_CSV)}"
    )


def stage_validate() -> None:
    import torch
    sys.path.insert(0, str(SCRIPT_DIR.parent.parent))
    from ml.topics.topic_mapper import Method5TopicMatcher, run_self_tests

    matcher = Method5TopicMatcher(enable_content_cache=False)
    print("[validate] self-tests:", run_self_tests())

    min_dt = min(TUNE_DATES) - timedelta(days=56)
    dts, titles, is_tune, is_na = [], [], [], []
    for path, flg in [(TRAIN_PATH, False), (TUNE_PATH, True)]:
        with open(path, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                ds = row["published_at_utc"][:10]
                d = date(int(ds[0:4]), int(ds[5:7]), int(ds[8:10]))
                if not flg and d < min_dt:
                    continue
                ttl = row["title"] or ""
                dts.append(d)
                titles.append(ttl)
                is_tune.append(flg)
                is_na.append(any(ord(c) > 127 for c in ttl))

    if matcher.device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    sims = matcher.score_titles(titles)
    if matcher.device == "cuda":
        torch.cuda.synchronize()
    print(f"[validate] scored {len(titles):,} rows in {time.perf_counter()-t0:.2f}s ({matcher.device})")

    hits_mat = sims >= matcher.thresholds[None, :]
    daily: dict[str, Counter[date]] = defaultdict(Counter)
    tm = t_tot = t_na = t_nam = 0
    for i in range(len(titles)):
        cols = hits_mat[i].nonzero()[0]
        if is_tune[i]:
            t_tot += 1
            if is_na[i]:
                t_na += 1
            if cols.size > 0:
                tm += 1
                if is_na[i]:
                    t_nam += 1
        for c in cols.tolist():
            daily[matcher.topic_ids[c]][dts[i]] += 1

    def crange(dc, s, e):
        tot, cur = 0, s
        while cur < e:
            tot += dc.get(cur, 0)
            cur += timedelta(days=1)
        return tot

    moms, rands, actives = [], [], []
    for as_of in TUNE_DATES:
        elig = []
        for tid in matcher.topic_ids:
            dc = daily[tid]
            p4 = crange(dc, as_of - timedelta(days=56), as_of - timedelta(days=28))
            l4 = crange(dc, as_of - timedelta(days=28), as_of)
            if p4 + l4 >= 10:
                n4 = crange(dc, as_of, as_of + timedelta(days=28))
                elig.append((tid, (l4 + 5) / (p4 + 5), (n4 + 5) / (l4 + 5)))
        ne = len(elig)
        nw = max(1, math.floor(ne * 0.20 + 0.5))
        winners = {x[0] for x in sorted(elig, key=lambda x: (-x[2], x[0]))[:nw]}
        top10 = [x[0] for x in sorted(elig, key=lambda x: (-x[1], x[0]))[:10]]
        moms.append(sum(1 for tid in top10 if tid in winners))
        rands.append(10.0 * len(winners) / ne)
        actives.append(ne)

    print(
        f"[validate] tuning_cov={100*tm/t_tot:.2f}% na_cov={100*t_nam/t_na:.2f}% "
        f"active={min(actives)}..{max(actives)}/{len(matcher.topic_ids)} "
        f"rand_avg={sum(rands)/5:.2f}/10 mom_avg={sum(moms)/5:.2f}/10 ({moms})"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["all", "seeds", "prototypes", "tune", "validate"], default="all")
    args = ap.parse_args()
    if args.stage in ("all", "seeds"):
        stage_seeds()
    if args.stage in ("all", "prototypes"):
        stage_prototypes()
    if args.stage in ("all", "tune"):
        stage_tune()
    if args.stage in ("all", "validate"):
        stage_validate()


if __name__ == "__main__":
    main()

import yaml
import os

def create_unified_taxonomy():
    # Classes from IndianFoodNet (30)
    ifnet_classes = ['AlooGobi', 'AlooMasala', 'Bhatura', 'BhindiMasala', 'Biryani', 'Chai', 'Chole', 'CoconutChutney', 'Dal', 'Dosa', 'DumAloo', 'FishCurry', 'Ghevar', 'GreenChutney', 'GulabJamun', 'Idli', 'Jalebi', 'Kebab', 'Kheer', 'Kulfi', 'Lassi', 'MuttonCurry', 'OnionPakoda', 'PalakPaneer', 'Poha', 'RajmaCurry', 'RasMalai', 'Samosa', 'ShahiPaneer', 'WhiteRice']
    
    # Classes from indianfood10 (10)
    if10_classes = ['alooparatha', 'rasgulla', 'biryani', 'chickentikka', 'palakpaneer', 'poha', 'khichdi', 'omelette', 'plainrice', 'chapati']
    
    khana_categories = [d for d in os.listdir("research/data/raw/khana") if os.path.isdir(os.path.join("research/data/raw/khana", d))]
    khana_classes = khana_categories

    # Normalize functions
    def normalize(name):
        return name.lower().replace(" ", "").replace("-", "")

    # Create Master List (Canonical Names)
    all_raw_classes = set(ifnet_classes) | set(if10_classes) | set(khana_classes)
    
    canonical_mapping = {}
    for c in all_raw_classes:
        norm = normalize(c)
        if norm not in canonical_mapping:
            canonical_mapping[norm] = c # Use the first one encountered as canonical or pick a style

    # Refine canonical names (prefer spaced lowercase for display, or CamelCase)
    # Let's use a standard list of 100+ items
    
    unified_list = sorted(list(set([normalize(c) for c in all_raw_classes])))
    
    taxonomy = {
        "nc": len(unified_list),
        "names": unified_list,
        "mapping": {
            "IndianFoodNet": {i: normalize(name) for i, name in enumerate(ifnet_classes)},
            "indianfood10": {i: normalize(name) for i, name in enumerate(if10_classes)},
            "Khana": {name: normalize(name) for name in khana_classes}
        }
    }

    os.makedirs("research/metadata", exist_ok=True)
    with open("research/metadata/unified_taxonomy.yaml", "w") as f:
        yaml.dump(taxonomy, f, sort_keys=False)

    print(f"✅ Unified taxonomy created with {len(unified_list)} classes.")
    print(f"Results saved to research/metadata/unified_taxonomy.yaml")

if __name__ == "__main__":
    create_unified_taxonomy()

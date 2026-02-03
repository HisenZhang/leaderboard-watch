import pandas as pd
import os
import json
from collections import Counter

DATA_DIR = 'data'
TEAM_ID_AHAHA = "kw1km3477edtzhlcc9x6v6tv"

def get_team_map():
    team_map = {TEAM_ID_AHAHA: "AHaHa"}
    cache_path = os.path.join(DATA_DIR, 'team_map.json')
    if os.path.exists(cache_path):
        try:
            with open(cache_path, 'r') as f:
                team_map.update(json.load(f))
        except: pass
    return team_map

def get_pareto_front_indices(df, higher_better=False):
    if df.empty: return []
    EPS = 1e-12
    # Sort by X asc, then Y (asc for min, desc for max)
    if not higher_better:
        sdf = df.sort_values(['x', 'y'], ascending=[True, True])
    else:
        sdf = df.sort_values(['x', 'y'], ascending=[True, False])
        
    indices = []
    best_y = float('inf') if not higher_better else float('-inf')
    last_x = None
    
    for idx, row in sdf.iterrows():
        cur_x, cur_y = row['x'], row['y']
        if not higher_better:
            if cur_y < best_y - EPS:
                best_y = cur_y
                last_x = cur_x
                indices.append(idx)
            elif abs(cur_y - best_y) < EPS and cur_x == last_x:
                indices.append(idx)
        else:
            if cur_y > best_y + EPS:
                best_y = cur_y
                last_x = cur_x
                indices.append(idx)
            elif abs(cur_y - best_y) < EPS and cur_x == last_x:
                indices.append(idx)
    return indices

def main():
    challenge_frontrunners = {}
    team_pareto_counts = Counter()
    team_total_submissions = Counter()
    team_challenges = {} # team -> set of challenges entered
    team_map = get_team_map()

    print(f"Analyzing local iQuHACK data from {DATA_DIR}...\n")
    
    # We'll use this order for the final report
    CHALLENGES = [
        "challenge_1", "challenge_2", "challenge_3", "challenge_4", "challenge_5",
        "challenge_6", "challenge_7", "challenge_8", "challenge_9", "challenge_10", "challenge_11"
    ]
    
    for ch_base in CHALLENGES:
        csv_path = os.path.join(DATA_DIR, f"{ch_base}.csv")
        if not os.path.exists(csv_path):
            continue

        df = pd.read_csv(csv_path)
        if df.empty: continue
        
        # Ensure team names are resolved if they are currently IDs
        df['team_name'] = df['team_name'].fillna(df['team_id']).apply(lambda x: team_map.get(str(x), str(x)))
        
        # Track all teams in this challenge
        ch_display_name = ch_base.replace('_', ' ').title()
        
        for idx, row in df.iterrows():
            team = str(row['team_name'])
            team_total_submissions[team] += 1
            if team not in team_challenges:
                team_challenges[team] = set()
            team_challenges[team].add(ch_display_name)

        front_indices = get_pareto_front_indices(df, higher_better=False)
        front_teams = df.loc[front_indices, 'team_name'].unique()
        
        names = sorted([str(name) for name in front_teams])
        challenge_frontrunners[ch_display_name] = names
        
        for name in names:
            team_pareto_counts[name] += 1

    WIDTH = 100
    print("="*WIDTH)
    print(f"{'CHALLENGE':<15} | {'TEAMS ON PARETO FRONT'}")
    print("-" * WIDTH)
    for ch_base in CHALLENGES:
        ch_display_name = ch_base.replace('_', ' ').title()
        teams = challenge_frontrunners.get(ch_display_name, ["No local data found"])
        print(f"{ch_display_name:<15} | {', '.join(teams)}")

    print("\n" + "="*WIDTH)
    print(f"{'TEAM NAME':<30} | {'PARETO':<10} | {'CHALLENGES':<12} | {'SUBMISSIONS'}")
    print("-" * WIDTH)
    # Sort teams by pareto counts (desc) then by challenges entered, then by total submissions
    sorted_teams = sorted(team_challenges.keys(), 
                         key=lambda x: (team_pareto_counts[x], len(team_challenges[x]), team_total_submissions[x]), 
                         reverse=True)
    
    for team in sorted_teams:
        p_count = team_pareto_counts[team]
        c_count = len(team_challenges[team])
        s_count = team_total_submissions[team]
        print(f"{str(team)[:30]:<30} | {p_count:<10} | {c_count:<12} | {s_count}")

    stats_data = []
    for team in sorted_teams:
        stats_data.append({
            "team": team,
            "pareto": team_pareto_counts[team],
            "challenges": len(team_challenges[team]),
            "submissions": team_total_submissions[team]
        })
    
    with open(os.path.join(DATA_DIR, "team_stats.json"), "w") as f:
        json.dump(stats_data, f, indent=4)
    print(f"Saved stats to {os.path.join(DATA_DIR, 'team_stats.json')}")

    print("\n" + "="*WIDTH)
    print(f"TEAM STATUS: AHaHa")
    print("-" * WIDTH)
    on_front = []
    not_on_front = []
    
    for ch_base in CHALLENGES:
        ch_display_name = ch_base.replace('_', ' ').title()
        teams = challenge_frontrunners.get(ch_display_name, [])
        if "AHaHa" in teams:
            on_front.append(ch_display_name)
        else:
            if ch_display_name in team_challenges.get("AHaHa", set()):
                not_on_front.append(ch_display_name)
            
    print(f"{'ON FRONT (' + str(len(on_front)) + ')':<20}: {', '.join(on_front)}")
    print(f"{'NOT ON FRONT (' + str(len(not_on_front)) + ')':<20}: {', '.join(not_on_front)}")
    print("="*WIDTH)

if __name__ == "__main__":
    main()

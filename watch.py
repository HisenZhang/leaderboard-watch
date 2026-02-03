import requests
import json
import matplotlib.pyplot as plt
import pandas as pd
import os
import time
from datetime import datetime
from matplotlib.lines import Line2D
import numpy as np

API_KEY = os.environ.get('IQUHACK_API_KEY', '')
TEAM_ID_AHAHA = 'kw1km3477edtzhlcc9x6v6tv'
BASE_URL = 'https://iquhack.superquantum.io'
HEADERS = {'Authorization': f'Bearer {API_KEY}'}

CHALLENGES = [
    {"name": "Challenge 1", "id": "hfk4yl78waxua488kct10nez"},
    {"name": "Challenge 2", "id": "d1ke37ekj5wvka32j951cgtq"},
    {"name": "Challenge 3", "id": "tmonc8fdtk31y6v291yhq494"},
    {"name": "Challenge 4", "id": "k3qdira9pnjiwujtsbfqmw40"},
    {"name": "Challenge 5", "id": "i3o9v5rt62ubbayeuvjldu9c"},
    {"name": "Challenge 6", "id": "v8qepz6kkkfsm7gp7rktw4bd"},
    {"name": "Challenge 7", "id": "vzzmmg86encz6thdck9r9gao"},
    {"name": "Challenge 8", "id": "vn0ycgpfdwxg6sb8isg11bvk"},
    {"name": "Challenge 9", "id": "pgp1t8kl977hsp4mljobzi9u"},
    {"name": "Challenge 10", "id": "bkd2kz00klu0et2jegts7x9q"},
    {"name": "Challenge 11", "id": "hh3s4oii2srjd9s393h8ot8k"},
]

plt.rcdefaults()

# Global styling for teams
team_styles = {}
team_cmap = plt.get_cmap('tab20')
# Set of markers to use for team variety
TEAM_MARKERS = ['o', 's', 'D', '^', 'v', 'p', 'P', 'X', 'h', '8', '<', '>']

def get_team_style(tid):
    if tid not in team_styles:
        color = team_cmap(len(team_styles) % 20)
        marker = TEAM_MARKERS[len(team_styles) % len(TEAM_MARKERS)]
        team_styles[tid] = {'color': color, 'marker': marker}
    return team_styles[tid]

def get_teams():
    print("Fetching teams...")
    team_map = {}
    # Load cache if exists
    cache_path = os.path.join('data', 'team_map.json')
    if os.path.exists(cache_path):
        try:
            with open(cache_path, 'r') as f:
                team_map = json.load(f)
        except: pass

    try:
        response = requests.get(f"{BASE_URL}/teams", headers=HEADERS, timeout=10)
        if response.status_code == 200:
            api_teams = {t['id']: t['name'] for t in response.json()}
            team_map.update(api_teams)
            # Save cache
            os.makedirs('data', exist_ok=True)
            with open(cache_path, 'w') as f:
                json.dump(team_map, f, indent=4)
    except Exception as e:
        print(f"Team fetch failed: {e}")
        
    # Hardcoded fallback for AHaHa
    team_map[TEAM_ID_AHAHA] = "AHaHa"
    return team_map

def get_pareto_front(points, y_higher_better=False):
    if not points:
        return []
        
    EPS = 1e-12
    # Sort by X ascending, then apply tie-breaking for Y
    if not y_higher_better:
        # For distance: small Y is better. If X same, sort Y asc.
        sorted_points = sorted(points, key=lambda p: (p['x'], p['y']))
    else:
        # For fidelity: large Y is better. If X same, sort Y desc.
        sorted_points = sorted(points, key=lambda p: (p['x'], -p['y']))
    
    front = []
    if not y_higher_better:
        min_y = float('inf')
        last_x = None
        for p in sorted_points:
            # Check if strictly better (with epsilon)
            if p['y'] < min_y - EPS:
                front.append(p)
                min_y = p['y']
                last_x = p['x']
            # Check if tied (including epsilon) at the same X
            elif abs(p['y'] - min_y) < EPS and p['x'] == last_x:
                front.append(p)
    else:
        max_y = float('-inf')
        last_x = None
        for p in sorted_points:
            if p['y'] > max_y + EPS:
                front.append(p)
                max_y = p['y']
                last_x = p['x']
            elif abs(p['y'] - max_y) < EPS and p['x'] == last_x:
                front.append(p)
    return front

def fetch_and_plot():
    os.makedirs('plots', exist_ok=True)
    team_map = get_teams()

    fig_summary, axes = plt.subplots(4, 3, figsize=(16, 18))
    axes = axes.flatten()

    fig_summary_linear, axes_linear = plt.subplots(4, 3, figsize=(16, 18))
    axes_linear = axes_linear.flatten()
    
    # Challenges where best T-gate count is 0 - use bar plots
    BAR_PLOT_CHALLENGES = ['Challenge 1', 'Challenge 5']

    for i, ch in enumerate(CHALLENGES):
        print(f"Processing {ch['name']}...")
        ax = axes[i]
        url = f"{BASE_URL}/submissions?challenge_id={ch['id']}"

        response_data = None
        for attempt in range(3):
            try:
                response = requests.get(url, headers=HEADERS, timeout=15)
                if response.status_code == 200:
                    response_data = response.json()
                    break
            except: pass
            time.sleep(0.5)

        if not response_data:
            ax.text(0.5, 0.5, f"{ch['name']}\nNo Data", ha='center', va='center')
            ax.set_axis_off()
            continue

        df = pd.DataFrame(response_data)
        
        def get_y(row):
            dist = row.get('operator_norm_distance')
            fid = row.get('fidelity')
            try:
                if dist is not None:
                    v = float(dist)
                    return v if v > 0 else 1e-15
                if fid is not None:
                    v = 1.0 - float(fid)
                    return v if v > 0 else 1e-15
            except: pass
            return 1e-15

        df['x'] = df['t_count'].apply(lambda v: float(v) if v is not None else 0.0)
        
        # Challenge 7 uses Fidelity, but user wants to plot Infidelity (1-y) on log scale
        is_ch7 = (ch['name'] == 'Challenge 7')
        uses_fidelity = df['operator_norm_distance'].isna().all() and df['fidelity'].notna().any()
        
        # We now treat all metrics as "lower is better" (Distance or Infidelity)
        y_higher_better = False
        
        def get_y(row):
            dist = row.get('operator_norm_distance')
            fid = row.get('fidelity')
            try:
                if y_higher_better and fid is not None:
                    return float(fid)
                if dist is not None:
                    v = float(dist)
                    return v if v > 0 else 1e-15
                if fid is not None:
                    v = 1.0 - float(fid)
                    return v if v > 0 else 1e-15
            except: pass
            return 1e-15

        df['y'] = df.apply(get_y, axis=1)
        df['created_at'] = pd.to_datetime(df['created_at'])
        
        if df.empty:
            ax.text(0.5, 0.5, f"{ch['name']}\nNo Data", ha='center', va='center')
            ax.set_axis_off()
            continue

        min_t, max_t = df['created_at'].min(), df['created_at'].max()
        df['time_rel'] = (df['created_at'] - min_t) / (max_t - min_t) if max_t != min_t else 1.0
        df['time_rel'] = df['time_rel'].fillna(1.0)

        # Check if this is a bar plot challenge (T-gate = 0 for best)
        is_bar_plot_challenge = ch['name'] in BAR_PLOT_CHALLENGES

        if is_bar_plot_challenge:
            # Filter to T-gate = 0 submissions only
            df_zero = df[df['x'] == 0].copy()

            if df_zero.empty:
                ax.text(0.5, 0.5, f"{ch['name']}\nNo T=0 submissions", ha='center', va='center')
                ax.set_axis_off()
                axes_linear[i].text(0.5, 0.5, f"{ch['name']}\nNo T=0 submissions", ha='center', va='center')
                axes_linear[i].set_axis_off()
                continue

            # Get best (minimum) error for each team
            best_per_team = df_zero.groupby('team_id')['y'].min().reset_index()
            # Truncate team names > 10 chars
            def truncate_name(tid):
                name = team_map.get(tid, tid[:8])
                return name[:10] + '..' if len(name) > 10 else name
            best_per_team['team_name'] = best_per_team['team_id'].map(truncate_name)
            # Sort by y value, then alphabetically by team name if tied
            best_per_team = best_per_team.sort_values(['y', 'team_name'])

            metric_name = "Infidelity (1-F)" if uses_fidelity else "Distance"

            # Create bar colors and edge styles - highlight AHaHa
            colors = []
            edge_colors = []
            linewidths = []
            ahaha_indices = []
            for idx, tid in enumerate(best_per_team['team_id']):
                if tid == TEAM_ID_AHAHA:
                    colors.append('gold')
                    edge_colors.append('black')
                    linewidths.append(2.5)
                    ahaha_indices.append(idx)
                else:
                    colors.append(get_team_style(tid)['color'])
                    edge_colors.append('none')
                    linewidths.append(0)

            # Helper to style x-axis labels with AHaHa bold (vertical bars)
            def style_xticklabels(ax_obj, team_ids, fontsize):
                ax_obj.set_xticks(range(len(best_per_team)))
                ax_obj.set_xticklabels(best_per_team['team_name'], fontsize=fontsize, rotation=60, ha='right')
                for idx, (label, tid) in enumerate(zip(ax_obj.get_xticklabels(), team_ids)):
                    if tid == TEAM_ID_AHAHA:
                        label.set_fontweight('bold')
                        label.set_color('darkgoldenrod')

            # Helper to format value labels nicely
            def format_value(val):
                if val == 0:
                    return '0'
                exp = int(np.floor(np.log10(abs(val))))
                mantissa = val / (10 ** exp)
                if abs(mantissa - round(mantissa)) < 0.01:
                    return f'{int(round(mantissa))}e{exp}'
                return f'{mantissa:.1f}e{exp}'

            # Summary plot (log scale) - vertical bars
            bars = ax.bar(range(len(best_per_team)), best_per_team['y'], color=colors)
            for idx, bar in enumerate(bars):
                bar.set_edgecolor(edge_colors[idx])
                bar.set_linewidth(linewidths[idx])
            style_xticklabels(ax, best_per_team['team_id'].tolist(), fontsize=9)
            ax.set_yscale('log')
            ax.set_xlabel('Team', fontsize=11)
            ax.set_ylabel(metric_name, fontsize=11)
            ax.set_title(f"{ch['name']} T=0 (n={len(df_zero)})", fontsize=13, fontweight='bold')
            ax.grid(True, axis='y', alpha=0.3)
            ax.tick_params(axis='y', labelsize=9)

            # Linear summary plot - vertical bars
            axl = axes_linear[i]
            bars_lin = axl.bar(range(len(best_per_team)), best_per_team['y'], color=colors)
            for idx, bar in enumerate(bars_lin):
                bar.set_edgecolor(edge_colors[idx])
                bar.set_linewidth(linewidths[idx])
            style_xticklabels(axl, best_per_team['team_id'].tolist(), fontsize=9)
            axl.set_yscale('log')
            axl.set_xlabel('Team', fontsize=11)
            axl.set_ylabel(metric_name, fontsize=11)
            axl.set_title(f"{ch['name']} T=0 (n={len(df_zero)})", fontsize=13, fontweight='bold')
            axl.grid(True, axis='y', alpha=0.3)
            axl.tick_params(axis='y', labelsize=9)

            # Individual bar plot - vertical bars
            fig_bar, ax_bar = plt.subplots(figsize=(max(12, len(best_per_team) * 0.8), 8))
            bars_ind = ax_bar.bar(range(len(best_per_team)), best_per_team['y'], color=colors)
            for idx, bar in enumerate(bars_ind):
                bar.set_edgecolor(edge_colors[idx])
                bar.set_linewidth(linewidths[idx])
            style_xticklabels(ax_bar, best_per_team['team_id'].tolist(), fontsize=11)
            ax_bar.set_yscale('log')
            ax_bar.set_xlabel('Team', fontsize=12)
            ax_bar.set_ylabel(metric_name, fontsize=12)
            ax_bar.set_title(f"{ch['name']} - Best {metric_name} at T-gate=0 ({len(best_per_team)} teams)", fontsize=14, fontweight='bold')
            ax_bar.tick_params(axis='y', labelsize=10)
            ax_bar.grid(True, axis='y', alpha=0.3)

            # Add value labels on top of bars
            for idx, (val, tid) in enumerate(zip(best_per_team['y'], best_per_team['team_id'])):
                fontweight = 'bold' if tid == TEAM_ID_AHAHA else 'normal'
                ax_bar.text(idx, val * 1.5, format_value(val), ha='center', va='bottom', fontsize=10, fontweight=fontweight, rotation=60)

            plt.tight_layout()
            plt.savefig(f"plots/{ch['name'].replace(' ', '_').lower()}.png", dpi=100)
            plt.close(fig_bar)

            # Linear individual plot - vertical bars
            os.makedirs('plots_linear', exist_ok=True)
            fig_bar_lin, ax_bar_lin = plt.subplots(figsize=(max(12, len(best_per_team) * 0.8), 8))
            bars_ind_lin = ax_bar_lin.bar(range(len(best_per_team)), best_per_team['y'], color=colors)
            for idx, bar in enumerate(bars_ind_lin):
                bar.set_edgecolor(edge_colors[idx])
                bar.set_linewidth(linewidths[idx])
            style_xticklabels(ax_bar_lin, best_per_team['team_id'].tolist(), fontsize=11)
            ax_bar_lin.set_yscale('log')
            ax_bar_lin.set_xlabel('Team', fontsize=12)
            ax_bar_lin.set_ylabel(metric_name, fontsize=12)
            ax_bar_lin.set_title(f"{ch['name']} - Best {metric_name} at T-gate=0 ({len(best_per_team)} teams)", fontsize=14, fontweight='bold')
            ax_bar_lin.tick_params(axis='y', labelsize=10)
            ax_bar_lin.grid(True, axis='y', alpha=0.3)

            for idx, (val, tid) in enumerate(zip(best_per_team['y'], best_per_team['team_id'])):
                fontweight = 'bold' if tid == TEAM_ID_AHAHA else 'normal'
                ax_bar_lin.text(idx, val * 1.5, format_value(val), ha='center', va='bottom', fontsize=10, fontweight=fontweight, rotation=60)

            plt.tight_layout()
            plt.savefig(f"plots_linear/{ch['name'].replace(' ', '_').lower()}.png", dpi=100)
            plt.close(fig_bar_lin)

            # Save CSV data (full data, not just T=0)
            os.makedirs('data', exist_ok=True)
            csv_df = df.copy()
            csv_df['team_name'] = csv_df['team_id'].map(lambda tid: team_map.get(tid, tid))
            csv_df.to_csv(f"data/{ch['name'].replace(' ', '_').lower()}.csv", index=False)

            continue  # Skip the regular scatter plot code for this challenge

        # Determine limits based ONLY on data points
        x_data_min, x_data_max = df['x'].min(), df['x'].max()
        y_data_min, y_data_max = df['y'].min(), df['y'].max()

        # Floor for log plotting calculations
        x_data_min_log = max(x_data_min, 0.1)

        # Add padding
        x_lims = (x_data_min_log * 0.8, x_data_max * 1.2)
        if y_higher_better:
            y_lims = (max(0, y_data_min - 0.1), min(1.0, y_data_max + 0.1))
        else:
            y_lims = (y_data_min * 0.5, y_data_max * 2.0)

        all_pts = df[['x', 'y']].to_dict('records')
        pareto_all = get_pareto_front(all_pts, y_higher_better=y_higher_better)
        ahaha = df[df['team_id'] == TEAM_ID_AHAHA]
        others = df[df['team_id'] != TEAM_ID_AHAHA]

        m_theory = 6 if ch['name'] == 'Challenge 8' else 15

        # 1. Plot Trends and Pareto Front (UNDER all dots)
        if pareto_all:
            px = np.array([p['x'] for p in pareto_all])
            py = np.array([p['y'] for p in pareto_all])
            tx = np.logspace(np.log10(x_data_min_log*0.5), np.log10(x_data_max*2), 100)
            
            # Plot trends for all challenges
            if y_higher_better:
                # Theory: distance d = 2^((K-x)/m) => fidelity y = 1 - 2^((K-x)/m)
                # K = x + m*log2(1-y)
                ks = px + m_theory * np.log2(1.0 - py + 1e-15)
                k_best = np.max(ks) # Max K for fidelity front
                ty = 1.0 - 2**np.clip((k_best - tx) / m_theory, -100, 10) # Clip for safety
                ax.plot(tx, ty, color='gray', linestyle='--', alpha=0.3, zorder=0)
            else:
                # Theory: x = m*log2(1/y) + K => y = 2^((K-x)/m)
                ks = px - m_theory * np.log2(1.0/(py + 1e-18))
                k_best = np.min(ks)
                ty = 2**np.clip((k_best - tx) / m_theory, -100, 100)
                ax.plot(tx, ty, color='gray', linestyle='--', alpha=0.3, zorder=0)

            # Experimental fit
            if len(py) > 1:
                try:
                    if y_higher_better:
                        # x = m*log2(1/(1-y)) + c
                        log_inv_err = np.log2(1.0 / (1.0 - py + 1e-15))
                        m_fit, c_fit = np.polyfit(log_inv_err, px, 1)
                        if m_fit > 0: # Only plot if fit is valid
                            ty_fit = 1.0 - 2**np.clip((c_fit - tx) / m_fit, -100, 10)
                            ax.plot(tx, ty_fit, color='orange', linestyle=':', alpha=0.5, zorder=0)
                    else:
                        log_inv_y = np.log2(1.0 / (py + 1e-18))
                        m_fit, c_fit = np.polyfit(log_inv_y, px, 1)
                        if m_fit > 0:
                            ty_fit = 2**np.clip((c_fit - tx) / m_fit, -100, 100)
                            ax.plot(tx, ty_fit, color='orange', linestyle=':', alpha=0.5, zorder=0)
                except: pass

            ax.step(np.maximum(px, 0.1), py, where='post', color='red', alpha=0.4, linewidth=1.5, zorder=1)

        # 2. Plot Dots
        for tid, group in others.groupby('team_id'):
            style = get_team_style(tid)
            ax.scatter(np.maximum(group['x'], 0.1), group['y'], color=style['color'], marker=style['marker'], alpha=0.8, s=20, zorder=3)
        if not ahaha.empty:
            ax.scatter(np.maximum(ahaha['x'], 0.1), ahaha['y'], color='gold', marker='*', alpha=1.0, s=80, edgecolors='black', zorder=10)
        
        metric_name = "Infidelity (1-F)" if uses_fidelity or is_ch7 else "Distance"
        ch_title = f"{ch['name']} " + ("(Infidelity)" if is_ch7 or uses_fidelity else "")
        weight = 'bold'

        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlim(x_lims)
        ax.set_ylim(y_lims)
        ax.set_xlabel('T-Count', fontsize=11)
        ax.set_ylabel(metric_name, fontsize=11)
        ax.grid(True, which="both", ls="-", alpha=0.1)
        ax.set_title(f"{ch_title} (n={len(df)})", fontsize=13, color='green' if not ahaha.empty else 'black', fontweight=weight)
        ax.tick_params(axis='both', labelsize=9)

        # Linear Summary Axis
        axl = axes_linear[i]
        if pareto_all:
            axl.plot(tx, ty, color='gray', linestyle='--', alpha=0.3, zorder=0)
            try:
                if 'ty_fit' in locals():
                    axl.plot(tx, ty_fit, color='orange', linestyle=':', alpha=0.5, zorder=0)
            except: pass
            axl.step(px, py, where='post', color='red', alpha=0.4, linewidth=1.5, zorder=1)

        for tid, group in others.groupby('team_id'):
            style = get_team_style(tid)
            axl.scatter(group['x'], group['y'], color=style['color'], marker=style['marker'], alpha=0.8, s=20, zorder=3)
        if not ahaha.empty:
            axl.scatter(ahaha['x'], ahaha['y'], color='gold', marker='*', alpha=1.0, s=80, edgecolors='black', zorder=10)

        axl.set_xscale('linear')
        axl.set_yscale('log')

        if pareto_all:
            xmin, xmax = px.min(), px.max()
            if xmin == xmax:
                axl.set_xlim(max(0, xmin - 5), xmax + 5)
            else:
                axl.set_xlim(max(0, xmin - 1.0), xmax * 1.2)
            axl.set_ylim(py.min() * 0.5, py.max() * 2.0)

        axl.set_xlabel('T-Count', fontsize=11)
        axl.set_ylabel(metric_name, fontsize=11)
        axl.grid(True, which="both", ls="-", alpha=0.1)
        axl.set_title(f"{ch_title} (n={len(df)})", fontsize=13, fontweight=weight)
        axl.tick_params(axis='both', labelsize=9)
        
        # Individual plot
        plt.figure(figsize=(12, 7))
        if pareto_all:
            plt.plot(tx, ty, color='gray', linestyle='--', alpha=0.6, label=f'Theory (m={m_theory}, K={k_best:.1f})', zorder=0)
            try:
                if 'ty_fit' in locals():
                    plt.plot(tx, ty_fit, color='orange', linestyle=':', linewidth=2, label='Exp Fit', zorder=0.5)
            except: pass
            plt.step(np.maximum(px, 0.1), py, where='post', color='red', alpha=0.6, linewidth=2, label='Pareto Front', zorder=1)

        for tid, group in others.groupby('team_id'):
            style = get_team_style(tid)
            plt.scatter(np.maximum(group['x'], 0.1), group['y'], color=style['color'], marker=style['marker'], alpha=0.9, s=50, label=team_map.get(tid, tid), zorder=3)
        if not ahaha.empty:
            plt.scatter(np.maximum(ahaha['x'], 0.1), ahaha['y'], color='gold', alpha=1.0, s=200, marker='*', edgecolors='black', label='AHaHa', zorder=10)
            
        plt.xscale('log')
        if not y_higher_better: plt.yscale('log')
        plt.xlim(x_lims)
        plt.ylim(y_lims)
        plt.grid(True, which="both", alpha=0.2)
        plt.title(f"{ch_title} - Submissions: {len(df)}", fontsize=14, fontweight=weight)
        plt.xlabel('T-Count', fontsize=12)
        plt.ylabel(metric_name, fontsize=12)
        plt.tick_params(axis='both', labelsize=10)
        plt.legend(loc='best', fontsize='x-small', ncol=2 if len(others.groupby('team_id')) > 10 else 1)
        plt.tight_layout()
        plt.savefig(f"plots/{ch['name'].replace(' ', '_').lower()}.png", dpi=100)
        
        # Save additional view: Linear X, Log Y (except Ch 7 which is Linear X, Linear Y)
        os.makedirs('plots_linear', exist_ok=True)
        plt.xscale('linear')
        if y_higher_better:
            plt.yscale('linear')
        else:
            plt.yscale('log')
        
        if pareto_all:
             px_min, px_max = px.min(), px.max()
             py_min, py_max = py.min(), py.max()
             
             # X limit (linear): just the pareto range (allow 0 on left)
             if px_min == px_max:
                 plt.xlim(max(0, px_min - 5), px_max + 5)
             else:
                 plt.xlim(max(0, px_min - 1.0), px_max * 1.2)
             
             # Y limit: just the pareto range
             if y_higher_better:
                 plt.ylim(max(0, py_min - 0.05), min(1.0, py_max + 0.05))
             else:
                 # Log scale padding
                 plt.ylim(py_min * 0.5, py_max * 2.0)

        # IMPORTANT: Use raw px/py and group['x'] for linear plots
        plt.close() # Close the log version
        plt.figure(figsize=(12, 7))
        if pareto_all:
            plt.plot(tx, ty, color='gray', linestyle='--', alpha=0.6, label=f'Theory (m={m_theory}, K={k_best:.1f})', zorder=0)
            try:
                if 'ty_fit' in locals():
                    plt.plot(tx, ty_fit, color='orange', linestyle=':', linewidth=2, label='Exp Fit', zorder=0.5)
            except: pass
            plt.step(px, py, where='post', color='red', alpha=0.6, linewidth=2, label='Pareto Front', zorder=1)

        for tid, group in others.groupby('team_id'):
            style = get_team_style(tid)
            plt.scatter(group['x'], group['y'], color=style['color'], marker=style['marker'], alpha=0.9, s=50, label=team_map.get(tid, tid), zorder=3)
        if not ahaha.empty:
            plt.scatter(ahaha['x'], ahaha['y'], color='gold', alpha=1.0, s=200, marker='*', edgecolors='black', label='AHaHa', zorder=10)

        plt.xscale('linear')
        plt.yscale('log')

        if pareto_all:
            if px_min == px_max:
                plt.xlim(max(0, px_min - 5), px_max + 5)
            else:
                plt.xlim(max(0, px_min - 1.0), px_max * 1.2)
            plt.ylim(py_min * 0.5, py_max * 2.0)

        plt.title(f"{ch_title} (Linear X) - Submissions: {len(df)}", fontsize=14, fontweight=weight)
        plt.xlabel('T-Count', fontsize=12)
        plt.ylabel(metric_name, fontsize=12)
        plt.tick_params(axis='both', labelsize=10)
        plt.grid(True, which="both", alpha=0.2)
        plt.legend(loc='best', fontsize='x-small', ncol=2 if len(others.groupby('team_id')) > 10 else 1)
        plt.tight_layout()
        plt.savefig(f"plots_linear/{ch['name'].replace(' ', '_').lower()}.png", dpi=100)
        plt.close()

        # Save CSV data
        os.makedirs('data', exist_ok=True)
        csv_df = df.copy()
        csv_df['team_name'] = csv_df['team_id'].map(lambda tid: team_map.get(tid, tid))
        csv_df.to_csv(f"data/{ch['name'].replace(' ', '_').lower()}.csv", index=False)

    # Generic legend in slot 12
    ax_legend = axes[11]
    ax_legend.set_axis_off()
    legend_elements = [
        Line2D([0], [0], color='gold', marker='*', linestyle='None', markersize=10, label='AHaHa'),
        Line2D([0], [0], color='red', lw=2, label='Pareto Front'),
        Line2D([0], [0], color='gray', lw=1, linestyle='--', label='Theory (m=15)'),
        Line2D([0], [0], color='orange', lw=1, linestyle=':', label='Exp Fit')
    ]
    sorted_teams = sorted(team_map.items(), key=lambda x: x[1])
    for tid, name in sorted_teams:
        if tid in team_styles:
            style = team_styles[tid]
            legend_elements.append(Line2D([0], [0], color=style['color'], marker=style['marker'], 
                                   linestyle='None', label=name))
    ax_legend.legend(handles=legend_elements, loc='center', fontsize='x-small', ncol=2, frameon=False, title="Team Legend")

    fig_summary.tight_layout()
    fig_summary.savefig('plots/all_challenges_summary.png', dpi=150)

    # Linear Summary Finalize
    ax_legend_lin = axes_linear[11]
    ax_legend_lin.set_axis_off()
    ax_legend_lin.legend(handles=legend_elements, loc='center', fontsize='x-small', ncol=2, frameon=False, title="Team Legend")

    fig_summary_linear.tight_layout()
    os.makedirs('plots_linear', exist_ok=True)
    fig_summary_linear.savefig('plots_linear/all_challenges_summary_linear.png', dpi=150)
    
    plt.close('all')
    
    # Update Team Stats JSON
    update_team_stats()
    print("Dashboard Updated.")

def update_team_stats():
    import json
    from collections import Counter
    DATA_DIR = 'data'
    CSV_FILES = [f.replace(' ', '_').lower() + '.csv' for f in [c['name'] for c in CHALLENGES]]
    
    team_pareto_counts = Counter()
    team_total_submissions = Counter()
    team_challenges = {} # team -> set of challenges entered
    
    for csv_file in CSV_FILES:
        csv_path = os.path.join(DATA_DIR, csv_file)
        if not os.path.exists(csv_path): continue
        df = pd.read_csv(csv_path)
        if df.empty: continue
        
        ch_name = csv_file.replace('.csv', '').replace('_', ' ').title()
        is_ch7 = ('Challenge 7' in ch_name)

        # Count submissions
        for team in df['team_name'].fillna('Unknown'):
            team_total_submissions[str(team)] += 1
            if team not in team_challenges: team_challenges[str(team)] = set()
            team_challenges[str(team)].add(ch_name)

        # Pareto Front
        points = df[['x', 'y']].to_dict('records')
        front = get_pareto_front(points, y_higher_better=is_ch7)
        front_teams = set()
        for p in front:
            # Match point back to team
            # Note: this is a bit slow but okay for small data
            matches = df[(abs(df['x'] - p['x']) < 1e-12) & (abs(df['y'] - p['y']) < 1e-12)]
            for t in matches['team_name'].unique():
                front_teams.add(str(t))
        
        for team in front_teams:
            team_pareto_counts[team] += 1

    sorted_teams = sorted(team_challenges.keys(), 
                         key=lambda x: (team_pareto_counts[x], len(team_challenges[x]), team_total_submissions[x]), 
                         reverse=True)
    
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

if __name__ == "__main__":
    import sys
    loop = "--loop" in sys.argv
    while True:
        fetch_and_plot()
        if not loop: break
        print("Sleeping 5m...")
        time.sleep(300)

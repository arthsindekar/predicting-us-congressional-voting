"""Build the modelling table: one row = one member's Yea/Nay vote on one roll call.

Whole roll calls are sampled first (nested, fixed seed), then votes are filtered and joined.
Congress first-1 is loaded for history only (never modelled); congresses first..last are modelled.
History features come only from the PREVIOUS congress; the party-only rule uses only EARLIER roll
calls; roll-call outcomes (party majority, contested flag) are kept for evaluation only and are
never features.
"""
import argparse, time
import duckdb

ap = argparse.ArgumentParser()
ap.add_argument("--chamber", required=True, choices=["House", "Senate"])
ap.add_argument("--first", type=int, default=114)
ap.add_argument("--last", type=int, default=118)
ap.add_argument("--frac", type=float, default=1.0, help="fraction of roll calls kept (nested by seed)")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--k_recent", type=int, default=25, help="window of earlier roll calls for the party-only rule")
ap.add_argument("--data", default="data")
ap.add_argument("--clean", action="store_true", help="Exclude presidential records and retrospective ideology columns")
ap.add_argument("--out", required=True)
a = ap.parse_args()

CH, F, L = a.chamber, a.first, a.last
t0 = time.perf_counter()
con = duckdb.connect()
con.execute("PRAGMA threads=4")
D = a.data

# --- members: party grouped D/R/O (100=Dem, 200=Rep, else other); President rows dropped
con.execute(f"""create table mem as select congress, chamber, icpsr, state_abbrev as state,
  case party_code when 100 then 'D' when 200 then 'R' else 'O' end as party, born,
  nominate_dim1, nominate_dim2
  from read_csv_auto('{D}/HSall_members.csv') where chamber <> 'President'""")
dups = con.execute("select count(*) from (select 1 from mem group by congress, chamber, icpsr having count(*)>1)").fetchall()[0][0]

# tenure = number of earlier congresses the member served in (either chamber)
con.execute("""create table ten as select icpsr, congress,
  count(*) over (partition by icpsr order by congress rows between unbounded preceding and 1 preceding) as tenure
  from (select distinct icpsr, congress from mem)""")
# Official House party divisions and Senate Historical Office party-division timelines.
# The 107th and 117th Senate changed control within a Congress (see final join).
assert 103 <= F <= L <= 119, "Control histories cover modeled Congresses 103 through 119"
con.execute("create table ctrl (congress integer, chamber varchar, ctrl_party varchar)")
dem_majorities = {"House": {103, 110, 111, 116, 117},
                  "Senate": {103, 107, 110, 111, 112, 113, 117, 118}}
con.executemany("insert into ctrl values (?, ?, ?)",
                [(c, CH, "D" if c in dem_majorities[CH] else "R") for c in range(F, L + 1)])

# --- votes: stream the big CSV, keep chamber and congresses F-1..L only (F-1 feeds history features)
con.execute(f"""create table v as select v.congress, v.rollnumber, v.icpsr, v.cast_code,
  case when v.cast_code in (1,2,3) then 1 when v.cast_code in (4,5,6) then 0 end as y, m.party
  from read_csv_auto('{D}/HSall_votes.csv') v
  left join mem m on m.congress=v.congress and m.chamber=v.chamber and m.icpsr=v.icpsr
  where v.chamber='{CH}' and v.congress between {F-1} and {L}""")
n_votes_raw = con.execute(f"select count(*) from v where congress>={F}").fetchall()[0][0]
unmatched = con.execute("select count(*) from v where party is null").fetchall()[0][0]

if a.clean:
    # Presidential positions appear in chamber vote exports without a matching legislator.
    unknown = con.execute(f"""select distinct icpsr from v where party is null except
        select icpsr from read_csv_auto('{D}/HSall_members.csv') where chamber='President'""").fetchall()
    assert not unknown, f"Unresolved member IDs: {unknown}"
    con.execute("delete from v where party is null")

# party majority per roll call (EVALUATION ONLY) and roll-call-level contested flag
con.execute("""create table pm as select congress, rollnumber, party,
  case when sum(y)*2>count(*) then 1 when sum(y)*2<count(*) then 0 end as pm_vote
  from v where y is not null and party in ('D','R') group by all""")
con.execute("""create table rcstat as select congress, rollnumber,
  case when greatest(sum(y), count(*)-sum(y))*1.0/count(*) < 0.9 then 1 else 0 end as contested
  from v where y is not null group by all""")
# history from the previous congress: party loyalty and participation
con.execute("""create table loy as select v.congress, v.icpsr, avg((v.y=pm.pm_vote)::int) as loyalty
  from v join pm on pm.congress=v.congress and pm.rollnumber=v.rollnumber and pm.party=v.party
  where v.y is not null and pm.pm_vote is not null group by 1,2""")
con.execute("""create table part as select congress, icpsr, avg((cast_code between 1 and 6)::int) as participation
  from v where cast_code<>0 group by 1,2""")

# party-only pre-vote rule: the party's Yea share over its K most recent EARLIER roll calls of the same
# vote type in this chamber (all roll calls, not only sampled ones); fewer than 5 earlier -> any vote type
K = a.k_recent
con.execute(f"""create table rcall as select congress, rollnumber, date, vote_question
  from read_csv_auto('{D}/HSall_rollcalls.csv') where chamber='{CH}' and congress between {F-1} and {L}""")
con.execute(f"""create table prate as select congress, rollnumber, party,
  case when cq >= 5 then yq*1.0/nq else ya*1.0/na end as party_recent_yea
  from (select p.congress, p.rollnumber, p.party,
          sum(p.yea) over wq as yq, sum(p.n) over wq as nq, count(*) over wq as cq,
          sum(p.yea) over wa as ya, sum(p.n) over wa as na
        from (select congress, rollnumber, party, sum(y) as yea, count(*) as n
              from v where y is not null and party is not null group by all) p
        join rcall r on r.congress=p.congress and r.rollnumber=p.rollnumber
        window wq as (partition by p.party, r.vote_question order by r.date, p.congress, p.rollnumber
                      rows between {K} preceding and 1 preceding),
               wa as (partition by p.party order by r.date, p.congress, p.rollnumber
                      rows between {K} preceding and 1 preceding))""")

# --- sample whole roll calls (nested: a larger frac contains every smaller sample)
con.execute(f"""create table rcs as select congress, rollnumber, date, session, vote_question, bill_number
  from (select *, (hash(congress*1000000+rollnumber+{a.seed}) % 1000000)/1000000.0 as k
        from read_csv_auto('{D}/HSall_rollcalls.csv') where chamber='{CH}' and congress between {F} and {L})
  where k < {a.frac}""")
n_rc = con.execute("select count(*) from rcs").fetchall()[0][0]

# --- final join. Feature columns are an explicit allowlist (no prob, no same-congress NOMINATE, no vote_result/yea/nay counts)
con.execute(f"""create table final as select
  v.congress, v.rollnumber, v.icpsr, rc.date, v.y,
  pm.pm_vote, case when v.party in ('D','R') and pm.pm_vote is not null then (v.y<>pm.pm_vote)::int end as defect,
  rcstat.contested,
  v.party, m.state,
  pmem.nominate_dim1 as prev_nominate_dim1, pmem.nominate_dim2 as prev_nominate_dim2,
  loy.loyalty as prev_party_loyalty, part.participation as prev_participation_rate,
  coalesce(t.tenure,0) as tenure, (coalesce(t.tenure,0)=0)::int as is_freshman,
  year(rc.date) - m.born as age,
  case when v.party='O' then null else (v.party=(case
       when '{CH}'='Senate' and v.congress=107 and rc.date between '2001-01-20' and '2001-06-05' then 'R'
       when '{CH}'='Senate' and v.congress=117 and rc.date<'2021-01-20' then 'R'
       else ctrl.ctrl_party end))::int end as party_controls_chamber,
  case when v.party='O' then null else (v.party=(case when rc.date<'1993-01-20' then 'R'
       when rc.date<'2001-01-20' then 'D' when rc.date<'2009-01-20' then 'R' when rc.date<'2017-01-20' then 'D' when rc.date<'2021-01-20' then 'R'
       when rc.date<'2025-01-20' then 'D' else 'R' end))::int end as same_party_as_president,
  pr.party_recent_yea,
  rc.vote_question,
  coalesce(nullif(regexp_extract(rc.bill_number,'^[A-Za-z]+',0),''),'NONE') as bill_type,
  rc.session,
  (rc.date - make_date(1789+2*(v.congress-1),1,3)) / 730.0 as position_in_congress
  from v
  join rcs rc on rc.congress=v.congress and rc.rollnumber=v.rollnumber
  left join mem m on m.congress=v.congress and m.chamber='{CH}' and m.icpsr=v.icpsr
  left join mem pmem on pmem.congress=v.congress-1 and pmem.chamber='{CH}' and pmem.icpsr=v.icpsr
  left join loy on loy.congress=v.congress-1 and loy.icpsr=v.icpsr
  left join part on part.congress=v.congress-1 and part.icpsr=v.icpsr
  left join ten t on t.congress=v.congress and t.icpsr=v.icpsr
  left join ctrl on ctrl.congress=v.congress and ctrl.chamber='{CH}'
  left join pm on pm.congress=v.congress and pm.rollnumber=v.rollnumber and pm.party=v.party
  left join rcstat on rcstat.congress=v.congress and rcstat.rollnumber=v.rollnumber
  left join prate pr on pr.congress=v.congress and pr.rollnumber=v.rollnumber and pr.party=v.party
  where v.congress between {F} and {L} and v.y is not null""")

# --- leakage guard
cols = [r[0] for r in con.sql("describe final").fetchall()]
banned = {"prob", "nominate_dim1", "nominate_dim2", "yea_count", "nay_count", "vote_result",
          "nominate_mid_1", "nominate_mid_2", "nominate_spread_1", "nominate_spread_2", "nominate_log_likelihood"}
assert not banned & set(cols), banned & set(cols)

if a.clean:
    duplicate = con.execute("""select 1 from final group by congress, rollnumber, icpsr
                               having count(*) > 1 limit 1""").fetchone()
    assert duplicate is None, "Duplicate legislator-vote keys"
projection = "final"
if a.clean:
    projection = "(select * exclude(prev_nominate_dim1, prev_nominate_dim2) from final)"
con.execute(f"copy {projection} to '{a.out}' (format parquet)")
n = con.execute("select count(*) from final").fetchall()[0][0]
s = con.sql("""select avg(y) yea_rate, avg(contested) contested_share, avg(defect) defect_rate,
   avg((prev_nominate_dim1 is null)::int) no_prev_nominate, avg((vote_question is null)::int) no_question,
   avg((age is null)::int) no_age, avg((party_recent_yea is null)::int) no_party_rule from final""").df().iloc[0].to_dict()
print(f"[{CH}] modelled congresses {F}-{L} (history-only congress {F-1})  frac={a.frac}  roll calls kept={n_rc}")
print(f"  votes in scope (any cast code)={n_votes_raw:,}  Yea/Nay rows kept={n:,}")
print(f"  unmatched member rows={unmatched}  duplicate member keys={dups}")
print("  " + "  ".join(f"{k}={v:.3f}" for k, v in s.items()))
print("  saved columns:", [c[0] for c in con.execute(f"describe select * from {projection}").fetchall()])
print(f"  preprocess time: {time.perf_counter()-t0:.1f}s -> {a.out}")

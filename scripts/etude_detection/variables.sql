-- Variables candidates de l'étude « améliorer la détection » (jours 1-11 seulement, jamais le test).
-- Tout s'arrête à l'heure précédente (step - 1) : aucune fuite depuis l'heure en cours.
create schema if not exists study;
drop table if exists study.h, study.f;
create table study.h as
select step, day, hour_of_day,
  count(*) filter (where in_scope) n_scope,
  count(*) filter (where type='TRANSFER' and amount>1e6 and oldbalance_dest=0) n_big_new
from silver.stg_transactions where day<=11 group by 1,2,3;
create table study.f as
with ds as (select name_dest, day, step, count(*) n, sum(amount) a from silver.stg_transactions where day<=11 group by 1,2,3),
dd as (select name_dest, day, step,
   coalesce(sum(n) over w,0)::float dest_n_today, coalesce(sum(a) over w,0)::float dest_amt_today
   from ds window w as (partition by name_dest,day order by step rows between unbounded preceding and 1 preceding)),
g as (select s.step,
   coalesce((select sum(n_scope) from study.h x where x.step=s.step-1),0)::float g_scope_1h,
   coalesce((select sum(n_big_new) from study.h x where x.step=s.step-1),0)::float g_big_1h,
   coalesce((select sum(n_big_new) from study.h x where x.step between s.step-3 and s.step-1),0)::float g_big_3h,
   coalesce((select sum(n_big_new) from study.h x where x.step between s.step-24 and s.step-1),0)::float g_big_24h
   from study.h s)
select f.*, d.dest_n_today, d.dest_amt_today, g.g_scope_1h, g.g_big_1h, g.g_big_3h, g.g_big_24h, l.is_fraud
from gold.fct_scoring_features f join silver.stg_transactions t using(tx_id)
join dd d on d.name_dest=t.name_dest and d.step=t.step join g on g.step=f.step
join silver.stg_fraud_labels l using (tx_id) where f.day<=11;

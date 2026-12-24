{{ config(severity='warn') }}
-- Alerte (non bloquante) : volume du dernier lot < 10 % de la médiane des 7 lots précédents.
with v as (select day, count(*) as n from {{ ref('stg_transactions') }} group by day),
last as (select max(day) as d from v),
ref as (
    select percentile_cont(0.5) within group (order by n) as med
    from v, last where v.day between last.d - 7 and last.d - 1
)
select v.day, v.n, ref.med
from v, last, ref
where v.day = last.d and ref.med is not null and v.n < 0.10 * ref.med

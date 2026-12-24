-- Chaque transaction du périmètre a exactement une ligne de variables (pas de perte à la jointure).
with s as (select day, count(*) n from {{ ref('stg_transactions') }} where in_scope group by day),
     g as (select day, count(*) n from {{ ref('fct_scoring_features') }} group by day)
select s.day, s.n as n_silver, coalesce(g.n, 0) as n_gold
from s left join g using (day)
where s.n <> coalesce(g.n, 0)

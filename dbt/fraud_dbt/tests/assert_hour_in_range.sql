select tx_id from {{ ref('stg_transactions') }}
where hour_of_day not between 0 and {{ var('steps_per_day') - 1 }}

{# Filtre incrémental : le jour demandé (var day) sinon les jours pas encore traités. #}
{% macro day_filter(day_column, this_day_column='day') -%}
    {%- if is_incremental() -%}
        {%- if var('day') is not none -%}
            {{ day_column }} = {{ var('day') }}
        {%- else -%}
            {{ day_column }} > (select coalesce(max({{ this_day_column }}), 0) from {{ this }})
        {%- endif -%}
    {%- else -%}
        true
    {%- endif -%}
{%- endmacro %}

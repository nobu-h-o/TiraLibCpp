#include <tiramisu/tiramisu.h>
#include <string>
#include <regex>
#include <unordered_set>
#include <unordered_map>
#include <tuple>
#include <TiraLibCPP/utils.h>
#include <TiraLibCPP/dbhelpers.h>

static void parse_or_throw(const std::string &action_str, std::smatch &match,
                           const std::regex &re)
{
    if (!std::regex_search(action_str, match, re))
    {
        throw std::invalid_argument(
            "Failed to parse schedule token: " + action_str);
    }
}

// Tiramisu schedules have the layout [dup, s0, L0, s1, L1, ..., sn]: loop
// level l is output dimension 2l+2 and the static (ordering) dimension in
// front of it is 2l+1.
static int loop_dim(int level) { return 2 * level + 2; }

static int number_of_loop_levels(tiramisu::computation *comp)
{
    return (isl_map_dim(comp->get_schedule(), isl_dim_out) - 2) / 2;
}

// True if loop level `level` takes a single value over the computation's
// iteration domain (padding added by align_schedules, or a tile loop whose
// tile covers the whole loop).
static bool loop_level_is_singleton(tiramisu::computation *comp, int level)
{
    isl_map *sched = isl_map_intersect_domain(
        isl_map_copy(comp->get_schedule()),
        isl_set_copy(comp->get_iteration_domain()));
    isl_set *range = isl_map_range(sched);
    int n = isl_set_dim(range, isl_dim_set);
    int d = loop_dim(level);
    range = isl_set_project_out(range, isl_dim_set, d + 1, n - d - 1);
    range = isl_set_project_out(range, isl_dim_set, 0, d);
    bool singleton = isl_set_is_singleton(range) == isl_bool_true;
    isl_set_free(range);
    return singleton;
}

// TiraLib numbers loops from the ISL AST, which omits loops that run once, so
// its level for a loop can be lower than Tiramisu's. Map a TiraLib level to
// Tiramisu's by counting only the levels that actually vary.
static int tree_level_to_tiramisu_level(tiramisu::computation *comp, int tree_level)
{
    int varying = -1;
    int n = number_of_loop_levels(comp);
    for (int level = 0; level < n; level++)
    {
        if (loop_level_is_singleton(comp, level))
            continue;
        if (++varying == tree_level)
            return level;
    }
    throw std::invalid_argument(
        "Loop level L" + std::to_string(tree_level) + " does not exist for " + comp->get_name());
}

// Deepest loop level shared by two computations, read from the static
// dimensions of their (aligned, ordered) schedules; -1 if they share none.
static int shared_loop_level(tiramisu::computation *a, tiramisu::computation *b)
{
    int n = std::min(number_of_loop_levels(a), number_of_loop_levels(b));
    int level = -1;
    for (int l = 0; l < n; l++)
    {
        isl_val *va = isl_map_plain_get_val_if_fixed(a->get_schedule(), isl_dim_out, loop_dim(l) - 1);
        isl_val *vb = isl_map_plain_get_val_if_fixed(b->get_schedule(), isl_dim_out, loop_dim(l) - 1);
        bool same = va && vb && !isl_val_is_nan(va) && !isl_val_is_nan(vb) && isl_val_eq(va, vb) == isl_bool_true;
        isl_val_free(va);
        isl_val_free(vb);
        if (!same)
            break;
        level = l;
    }
    return level;
}

// Tiramisu's explanation of the last failed legality check, or "null".
static std::string last_violation_or_null()
{
    std::string violation = tiramisu::get_last_legality_violation();
    return violation.empty() ? "null" : violation;
}

bool apply_action(std::string action_str, tiramisu::function *implicit_function, Result &result)
{
    if (action_str.empty()) return true;
    bool is_legal = true;
    switch (action_str[0])
    {
    case 'P':
    {
        std::string regex_str = "P\\(L(\\d),comps=\\[([\\w', ]*)\\]\\)";
        std::regex re(regex_str);
        std::smatch match;
        parse_or_throw(action_str, match, re);
        int level = std::stoi(match[1]);
        std::string comps_str = match[2];
        comps_str.erase(std::remove_if(comps_str.begin(), comps_str.end(), isSingleQuoteOrWhiteSpace), comps_str.end());
        auto parsed_comps = get_comps(comps_str, implicit_function);
        std::vector<tiramisu::computation *> comps;
        std::unordered_set<tiramisu::computation *> seen;
        for (auto comp : parsed_comps)
        {
            if (seen.insert(comp).second)
                comps.push_back(comp);
        }

        tiramisu::prepare_schedules_for_legality_checks(true);
        is_legal = tiramisu::loop_parallelization_is_legal(level, comps);

        for (auto comp : comps)
            comp->tag_parallel_level(level);
        break;
    }
    case 'U':
    {
        bool check_only = action_str.rfind("UCheck(", 0) == 0;
        std::string regex_str = check_only
            ? "UCheck\\(L(-?\\d+),(\\d+),comps=\\[([\\w', ]*)\\]\\)"
            : "U\\(L(-?\\d+),(\\d+),comps=\\[([\\w', ]*)\\]\\)";
        std::regex re(regex_str);
        std::smatch match;
        parse_or_throw(action_str, match, re);
        int level = std::stoi(match[1]);
        int factor = std::stoi(match[2]);
        std::string comps_str = match[3];
        comps_str.erase(std::remove_if(comps_str.begin(), comps_str.end(), isSingleQuoteOrWhiteSpace), comps_str.end());
        auto comps = get_comps(comps_str, implicit_function);

        if (level == -1)
        {
            // Resolve "innermost loop" against the current schedule, which
            // reflects previously applied actions (e.g. tile). Cross-comp
            // mismatch is detected via the iteration domain (untouched by
            // align_schedules' padding) so we catch the gemver-style case
            // where A_hat is 2D and x is 1D even if their schedules have
            // already been padded to a common width by an earlier
            // prepare_schedules_for_legality_checks().
            // Schedule layout is [0, 0, i1, 0, i2, 0, ...]
            // (see loop_level_into_dynamic_dimension in tiramisu_core.cpp);
            // loop count = (out_dims - 2) / 2.
            if (comps.empty())
            {
                throw std::invalid_argument(
                    "U(L-1,...): no computations to unroll");
            }
            auto iter_dim_of = [](tiramisu::computation *c) {
                return isl_set_dim(c->get_iteration_domain(), isl_dim_set);
            };
            int reference_iter_dim = iter_dim_of(comps.front());
            for (auto comp : comps)
            {
                if (iter_dim_of(comp) != reference_iter_dim)
                {
                    throw std::invalid_argument(
                        "U(L-1,...) requires all target computations to "
                        "share the same innermost loop depth. Split "
                        "non-perfectly-nested computations into separate "
                        "U(...) actions.");
                }
            }
            int sched_dims =
                isl_map_dim(comps.front()->get_schedule(), isl_dim_out);
            level = (sched_dims - 2) / 2 - 1;
        }

        tiramisu::prepare_schedules_for_legality_checks(true);

        is_legal = loop_unrolling_is_legal(level, comps);

        if (check_only)
            break;

        for (auto comp : comps)
        {
            comp->unroll(level, factor);
        }

        // Unrolling splits the shared loop of each computation independently,
        // which fissions computations that were fused into one loop each. The
        // LOOPer autoscheduler re-establishes the intended fusion afterwards
        // (via order_computations_from_ast). Replicate that for the unrolled
        // group: re-issue the .after() ordering at their (now deeper) innermost
        // loop level so codegen keeps them fused. Without this, a subset-unroll
        // of mutually dependent computations (e.g. deriche's recursive filter)
        // is distributed and produces wrong results.
        if (comps.size() > 1)
        {
            int sched_dims = isl_map_dim(comps.front()->get_schedule(), isl_dim_out);
            int innermost_level = (sched_dims - 2) / 2 - 1;
            for (size_t i = 1; i < comps.size(); i++)
                comps[i]->after(*comps[i - 1], innermost_level);
        }
        break;
    }
    case 'I':
    {
        std::string regex_str = "I\\(L(\\d),L(\\d),comps=\\[([\\w', ]*)\\]\\)";
        std::regex re(regex_str);
        std::smatch match;
        parse_or_throw(action_str, match, re);
        int level1 = std::stoi(match[1]);
        int level2 = std::stoi(match[2]);
        std::string comps_str = match[3];
        comps_str.erase(std::remove_if(comps_str.begin(), comps_str.end(), isSingleQuoteOrWhiteSpace), comps_str.end());
        auto comps = get_comps(comps_str, implicit_function);
        for (auto comp : comps)
        {
            comp->interchange(level1, level2);
        }
        break;
    }
    case 'R':
    {
        std::string regex_str = "R\\(L(\\d),comps=\\[([\\w', ]*)\\]\\)";
        std::regex re(regex_str);
        std::smatch match;
        parse_or_throw(action_str, match, re);
        int level = std::stoi(match[1]);
        std::string comps_str = match[2];
        comps_str.erase(std::remove_if(comps_str.begin(), comps_str.end(), isSingleQuoteOrWhiteSpace), comps_str.end());
        auto comps = get_comps(comps_str, implicit_function);
        for (auto comp : comps)
        {
            comp->loop_reversal(level);
        }
        break;
    }
    case 'S':
    {
        // For [i', j']^T = [[alpha, beta], [gamma, sigma]] [i, j]^T,
        // the four-factor form supplies the complete matrix in row-major order.
        // The legacy two-factor form supplies alpha and beta; Tiramisu computes
        // gamma and sigma such that alpha * sigma - beta * gamma = 1.
        std::regex four_factor_re(
            "S\\(L(\\d),L(\\d),(-?\\d+),(-?\\d+),(-?\\d+),(-?\\d+),comps=\\[([\\w', ]*)\\]\\)");
        std::regex two_factor_re(
            "S\\(L(\\d),L(\\d),(-?\\d+),(-?\\d+),comps=\\[([\\w', ]*)\\]\\)");
        std::smatch match;
        bool has_four_factors = std::regex_search(action_str, match, four_factor_re);
        if (!has_four_factors)
        {
            parse_or_throw(action_str, match, two_factor_re);
        }
        int level1 = std::stoi(match[1]);
        int level2 = std::stoi(match[2]);
        int factor1 = std::stoi(match[3]);
        int factor2 = std::stoi(match[4]);
        int factor3 = has_four_factors ? std::stoi(match[5]) : 0;
        int factor4 = has_four_factors ? std::stoi(match[6]) : 0;
        std::string comps_str = match[has_four_factors ? 7 : 5];
        comps_str.erase(std::remove_if(comps_str.begin(), comps_str.end(), isSingleQuoteOrWhiteSpace), comps_str.end());
        auto comps = get_comps(comps_str, implicit_function);
        if (!has_four_factors && factor1 == 0 && factor2 == 0)
        {
            auto auto_skewing_result = implicit_function->skewing_local_solver(comps, level1, level2, 1);

            // check outer parallelism factors
            auto outer_factors = std::get<0>(auto_skewing_result);
            if (outer_factors.size() > 0)
            {
                factor1 = outer_factors.at(0).first;
                factor2 = outer_factors.at(0).second;
            }
            else
            {
                // check the inner parallelism factors
                auto inner_factors = std::get<1>(auto_skewing_result);
                if (inner_factors.size() > 0)
                {
                    factor1 = inner_factors.at(0).first;
                    factor2 = inner_factors.at(0).second;
                }
                else
                {
                    // no factors found
                    is_legal = false;
                }
            }
        }
        if (is_legal)
        {
            result.additional_info = "skewing_factors:" + std::to_string(factor1) + "," + std::to_string(factor2);
            if (has_four_factors)
            {
                result.additional_info += "," + std::to_string(factor3) + "," + std::to_string(factor4);
            }
            for (auto comp : comps)
            {
                if (has_four_factors)
                {
                    comp->skew(level1, level2, factor1, factor2, factor3, factor4);
                }
                else
                {
                    comp->skew(level1, level2, factor1, factor2);
                }
            }
        }

        break;
    }
    case 'F':
    {
        std::string regex_str = "F\\(L(\\d),comps=\\[([\\w', ]*)\\]\\)";
        std::regex re(regex_str);
        std::smatch match;
        parse_or_throw(action_str, match, re);
        int level = std::stoi(match[1]);
        std::string comps_str = match[2];
        comps_str.erase(std::remove_if(comps_str.begin(), comps_str.end(), isSingleQuoteOrWhiteSpace), comps_str.end());
        auto comps = get_comps(comps_str, implicit_function);
        // only accept fusion of two computations
        assert(comps.size() == 2);
        implicit_function->fuse_comps_sched_graph(comps[0], comps[1], level);

        tiramisu::prepare_schedules_for_legality_checks(true);
        std::vector<int> levels = {};
        for (int i = 0; i <= level; i++)
        {
            levels.push_back(i);
        }
        std::vector<std::tuple<tiramisu::var, int>> factors = tiramisu::global::get_implicit_function()->correcting_loop_fusion_with_shifting({comps[0]}, *comps[1], levels);
        for (const auto &tuple : factors)
        {
            tiramisu::var var = std::get<0>(tuple);
            int value = std::get<1>(tuple);

            if (value != 0)
            {
                comps[1]->shift(var, value);
            }
        }

        is_legal &= factors.size() > 0;
        break;
    }
    case 'D':
    {
        // D(L<level>,comps=[<comp>],distribution=[[c0,c1],[c2],...]): split the
        // loop at <level> enclosing <comp> so that each group of computations
        // gets its own copy of the loop. Computations in the same group stay
        // fused; the relative order of the computations is unchanged.
        std::regex re("D\\(L(\\d+),comps=\\[([\\w', ]*)\\],distribution=\\[(.*)\\]\\)");
        std::smatch match;
        parse_or_throw(action_str, match, re);
        int tree_level = std::stoi(match[1]);
        std::string comps_str = match[2];
        comps_str.erase(std::remove_if(comps_str.begin(), comps_str.end(), isSingleQuoteOrWhiteSpace), comps_str.end());
        auto anchor = get_comps(comps_str, implicit_function);
        if (anchor.size() != 1)
            throw std::invalid_argument("Distribution needs exactly one anchor computation: " + action_str);

        std::unordered_map<tiramisu::computation *, int> group_of;
        std::string groups_str = match[3];
        std::regex group_re("\\[([\\w', ]*)\\]");
        int nb_groups = 0;
        for (std::sregex_iterator it(groups_str.begin(), groups_str.end(), group_re), end; it != end; ++it)
        {
            std::string group_str = (*it)[1];
            group_str.erase(std::remove_if(group_str.begin(), group_str.end(), isSingleQuoteOrWhiteSpace), group_str.end());
            if (group_str.empty())
                continue;
            for (auto comp : get_comps(group_str, implicit_function))
            {
                if (!group_of.emplace(comp, nb_groups).second)
                    throw std::invalid_argument(
                        "Computation " + comp->get_name() + " is in two distribution groups: " + action_str);
            }
            nb_groups++;
        }
        if (nb_groups < 2)
            throw std::invalid_argument("Distribution needs at least two groups: " + action_str);

        tiramisu::prepare_schedules_for_legality_checks(true);
        int level = tree_level_to_tiramisu_level(anchor[0], tree_level);

        // Walk the schedule chain and record the level at which each pair of
        // consecutive computations is ordered. A pair from different groups
        // that is still fused at `level` or deeper is cut just above it; the
        // other pairs keep their level. Tiramisu's after() only ever raises a
        // level, so the chain is cleared and rebuilt with the new levels.
        tiramisu::computation *head = anchor[0];
        while (head->get_predecessor() != nullptr)
            head = head->get_predecessor();
        std::vector<tiramisu::computation *> chain = {head};
        while (chain.back()->get_successor() != nullptr)
            chain.push_back(chain.back()->get_successor());
        // Like fuse_comps_sched_graph, this assumes the program is ordered as
        // a single chain (true for programs written with then()).
        std::unordered_set<tiramisu::computation *> in_chain(chain.begin(), chain.end());
        for (auto &entry : group_of)
            if (!in_chain.count(entry.first))
                throw std::invalid_argument("Distribution needs all computations in one schedule chain: " + action_str);

        std::vector<int> levels;
        bool cut = false;
        for (size_t i = 0; i + 1 < chain.size(); i++)
        {
            int pair_level = shared_loop_level(chain[i], chain[i + 1]);
            auto g_cur = group_of.find(chain[i]), g_succ = group_of.find(chain[i + 1]);
            if (g_cur != group_of.end() && g_succ != group_of.end() &&
                g_cur->second != g_succ->second && pair_level >= level)
            {
                pair_level = level - 1;
                cut = true;
            }
            levels.push_back(pair_level);
        }
        if (!cut)
            throw std::invalid_argument("Distribution does not split any loop: " + action_str);

        tiramisu::clear_implicit_function_sched_graph();
        for (size_t i = 0; i + 1 < chain.size(); i++)
            chain[i]->then(*chain[i + 1], levels[i]);

        tiramisu::prepare_schedules_for_legality_checks(true);
        break;
    }
    case 'E':
    {
        // E(L<level>,comps=[<comp>]): expand the temporary buffer written by
        // <comp> along its loop at <level> (function::expand_buffer_along_loop).
        // E(comps=[<comp>]): Tiramisu's expand() of that one computation.
        std::regex loop_re("E\\(L(\\d+),comps=\\[([\\w', ]*)\\]\\)");
        std::regex comp_re("E\\(comps=\\[([\\w', ]*)\\]\\)");
        std::smatch match;
        bool along_loop = std::regex_search(action_str, match, loop_re);
        if (!along_loop)
            parse_or_throw(action_str, match, comp_re);
        std::string comps_str = match[along_loop ? 2 : 1];
        comps_str.erase(std::remove_if(comps_str.begin(), comps_str.end(), isSingleQuoteOrWhiteSpace), comps_str.end());
        auto comps = get_comps(comps_str, implicit_function);
        if (comps.size() != 1)
            throw std::invalid_argument("Expansion needs exactly one computation: " + action_str);
        if (!along_loop)
        {
            comps[0]->expand(true);
            break;
        }
        tiramisu::prepare_schedules_for_legality_checks(true);
        int level = tree_level_to_tiramisu_level(comps[0], std::stoi(match[1]));
        is_legal = implicit_function->expand_buffer_along_loop(comps[0], level);
        break;
    }
    case 'T':
    {
        if (action_str[1] == '1')
        {
            std::string regex_str = "T1\\(L(\\d),(\\d+),comps=\\[([\\w', ]*)\\]\\)";
            std::regex re(regex_str);
            std::smatch match;
            parse_or_throw(action_str, match, re);
            int level1 = std::stoi(match[1]);
            int factor1 = std::stoi(match[2]);
            std::string comps_str = match[3];
            comps_str.erase(std::remove_if(comps_str.begin(), comps_str.end(), isSingleQuoteOrWhiteSpace), comps_str.end());
            // COMPS NEED TO BE ORDERED BY APPEARANCE
            auto comps = get_comps(comps_str, implicit_function);
            for (auto comp : comps)
            {
                comp->tile(level1, factor1);
            }
            if (comps.size() > 1)
                implicit_function->fuse_comps_after_tiling(comps, 1);
        }
        else if (action_str[1] == '2')
        {
            std::string regex_str = "T2\\(L(\\d),L(\\d),(\\d+),(\\d+),comps=\\[([\\w', ]*)\\]\\)";
            std::regex re(regex_str);
            std::smatch match;
            parse_or_throw(action_str, match, re);
            int level1 = std::stoi(match[1]);
            int level2 = std::stoi(match[2]);
            int factor1 = std::stoi(match[3]);
            int factor2 = std::stoi(match[4]);
            std::string comps_str = match[5];
            comps_str.erase(std::remove_if(comps_str.begin(), comps_str.end(), isSingleQuoteOrWhiteSpace), comps_str.end());
            // COMPS NEED TO BE ORDERED BY APPEARANCE
            auto comps = get_comps(comps_str, implicit_function);
            for (auto comp : comps)
            {
                comp->tile(level1, level2, factor1, factor2);
            }
            if (comps.size() > 1)
                implicit_function->fuse_comps_after_tiling(comps, 2);
        }
        else if (action_str[1] == '3')
        {
            std::string regex_str = "T3\\(L(\\d),L(\\d),L(\\d),(\\d+),(\\d+),(\\d+),comps=\\[([\\w', ]*)\\]\\)";
            std::regex re(regex_str);
            std::smatch match;
            parse_or_throw(action_str, match, re);
            int level1 = std::stoi(match[1]);
            int level2 = std::stoi(match[2]);
            int level3 = std::stoi(match[3]);
            int factor1 = std::stoi(match[4]);
            int factor2 = std::stoi(match[5]);
            int factor3 = std::stoi(match[6]);
            std::string comps_str = match[7];
            comps_str.erase(std::remove_if(comps_str.begin(), comps_str.end(), isSingleQuoteOrWhiteSpace), comps_str.end());
            auto comps = get_comps(comps_str, implicit_function);
            for (auto comp : comps)
            {
                comp->tile(level1, level2, level3, factor1, factor2, factor3);
            }
            if (comps.size() > 1)
                implicit_function->fuse_comps_after_tiling(comps, 3);
        }
        else
        {
            throw std::invalid_argument("Tiling only supports 1D, 2D, and 3D");
        }
        break;
    }
    case 'M':
    {
        std::string regex_str = "M\\(\\[([\\d, ]+)\\],comps=\\[([\\w', ]*)\\]\\)";
        std::regex re(regex_str);
        std::smatch match;
        parse_or_throw(action_str, match, re);
        std::string factors_str = match[1];
        factors_str.erase(std::remove_if(factors_str.begin(), factors_str.end(), isSingleQuoteOrWhiteSpace), factors_str.end());
        std::vector<int> factors;
        // go through the string and extract the factors
        std::stringstream ss(factors_str);
        int i;
        while (ss >> i)
        {
            factors.push_back(i);
            if (ss.peek() == ',')
                ss.ignore();
        }

        // get the square root of the number of factors
        int num_factors = factors.size();
        int num_dims = (int)std::sqrt(num_factors);

        // check that the number of factors is a perfect square
        assert(num_dims * num_dims == num_factors);

        // seperate the factors into the different dimensions
        std::vector<std::vector<int>> factors_2d;
        for (int i = 0; i < num_dims; i++)
        {
            std::vector<int> row;
            for (int j = 0; j < num_dims; j++)
            {
                row.push_back(factors[i * num_dims + j]);
            }
            factors_2d.push_back(row);
        }

        std::string comps_str = match[2];
        comps_str.erase(std::remove_if(comps_str.begin(), comps_str.end(), isSingleQuoteOrWhiteSpace), comps_str.end());
        auto comps = get_comps(comps_str, implicit_function);

        // check that there is only one computation
        assert(comps.size() == 1);

        // apply the transformation
        comps[0]->matrix_transform(factors_2d);
        break;
    }

    default:
        throw std::invalid_argument(
            "Unknown schedule token: " + action_str);
    }

    return is_legal;
}

bool apply_actions_from_schedule_str(std::string schedule_str, tiramisu::function *implicit_function, Result &result)
{
    // Normalize: drop all whitespace and canonicalize quotes so the
    // per-action regexes can stay strict. Tiramisu identifiers are \w+,
    // so stripping whitespace inside the schedule string is lossless.
    schedule_str.erase(std::remove_if(schedule_str.begin(), schedule_str.end(),
                                      [](unsigned char c) { return std::isspace(c); }),
                       schedule_str.end());
    std::replace(schedule_str.begin(), schedule_str.end(), '"', '\'');

    std::string delimiter = "|";
    size_t pos = 0;
    std::vector<std::string> tokens;
    while ((pos = schedule_str.find(delimiter)) != std::string::npos)
    {
        tokens.push_back(schedule_str.substr(0, pos));
        schedule_str.erase(0, pos + delimiter.length());
    }
    tokens.push_back(schedule_str);

    // Expansion changes where values are stored, not when they are computed,
    // and is defined on the original loops, so it has to come first.
    bool seen_other = false;
    for (auto &token : tokens)
    {
        if (token.empty())
            continue;
        if (token[0] != 'E')
            seen_other = true;
        else if (seen_other)
            throw std::invalid_argument(
                "Expansion must come before every other transformation: " + token);
    }

    bool is_legal = true;
    for (size_t index = 0; index < tokens.size(); index++)
    {
        tiramisu::clear_last_legality_violation();
        bool action_is_legal = apply_action(tokens[index], implicit_function, result);
        if (!action_is_legal && result.violation.empty())
            result.violation = "{\"stage\":\"action\",\"action_index\":" + std::to_string(index) +
                               ",\"action\":\"" + tokens[index] + "\",\"reason\":" +
                               last_violation_or_null() + "}";
        is_legal &= action_is_legal;
    }

    return is_legal;
}

Result schedule_str_to_result(std::string function_name, std::string schedule_str, Operation operation, std::vector<tiramisu::buffer *> buffers)
{
    Result result = {
        .name = function_name,
        .legality = false,
        .exec_times = "",
        .additional_info = "",
        .success = true,
    };

    auto implicit_function = tiramisu::global::get_implicit_function();

    tiramisu::prepare_schedules_for_legality_checks();
    tiramisu::perform_full_dependency_analysis();
    bool is_legal = true;

    is_legal &= apply_actions_from_schedule_str(schedule_str, implicit_function, result);

    tiramisu::prepare_schedules_for_legality_checks();
    tiramisu::clear_last_legality_violation();
    bool dependencies_are_legal = tiramisu::check_legality_of_function();
    if (!dependencies_are_legal && result.violation.empty())
        result.violation = "{\"stage\":\"final\",\"check\":\"dependencies\",\"reason\":" +
                           last_violation_or_null() + "}";
    is_legal &= dependencies_are_legal;
    // Re-verify parallelization on the final schedule: a parallel tag applied
    // earlier may have been invalidated by a later interchange/tiling.
    tiramisu::clear_last_legality_violation();
    bool parallelism_is_legal = tiramisu::check_legality_of_parallelism();
    if (!parallelism_is_legal && result.violation.empty())
        result.violation = "{\"stage\":\"final\",\"check\":\"parallelism\",\"reason\":" +
                           last_violation_or_null() + "}";
    is_legal &= parallelism_is_legal;
    result.legality = is_legal;
    // Code-generation AST construction is only valid after the transformed
    // schedule passes legality.  Besides avoiding work for rejected schedules,
    // this keeps illegal helper/update domains out of ISL's AST builder.
    if (is_legal)
    {
        implicit_function->gen_time_space_domain();
        implicit_function->gen_isl_ast();
        result.isl_ast =
            implicit_function->generate_isl_ast_representation_string(
                nullptr, 0, "");
    }

    bool should_execute = operation == Operation::execution ||
                          operation == Operation::execution_no_check;
    bool legality_required = operation != Operation::execution_no_check;
    if (should_execute && (is_legal || !legality_required))
    {
        tiramisu::codegen(buffers, function_name + ".o");

        std::string gpp_command = "g++";
        std::string wrapper_cmd = "./" + function_name + "_wrapper";

        std::string gcc_cmd = gpp_command + " -shared -o " + function_name + ".o.so " + function_name + ".o";
        // run the command and retrieve the execution status
        int status = system(gcc_cmd.c_str());
        assert(status != 139 && "Segmentation Fault when trying to execute schedule");
        // write the wrapper to a file if it does not exist
        if (!file_exists(function_name + "_wrapper"))
        {
// if USE_SQLITE is defined, write the wrapper to a file else raise an error
#ifdef USE_SQLITE
            if (write_wrapper_from_db(function_name))
            {
                std::cout << "Error: could not write wrapper to file" << std::endl;
                // exit with error
                exit(1);
            };
#else
            compile_wrapper(function_name);
#endif
        }
        // run the wrapper
        auto res_tuple = exec(wrapper_cmd.c_str());
        result.success = std::get<0>(res_tuple);
        result.exec_times = std::get<1>(res_tuple);
        // remove new line character
        if (!result.exec_times.empty() && result.exec_times[result.exec_times.length() - 1] == '\n')
        {
            result.exec_times.erase(result.exec_times.length() - 1);
        }
    }
    return result;
}

void schedule_str_to_result_str(std::string function_name, std::string schedule_str, Operation operation, std::vector<tiramisu::buffer *> buffers)
{
    if (operation == Operation::annotations)
    {
        auto ast = tiramisu::auto_scheduler::syntax_tree(tiramisu::global::get_implicit_function(), {});
        std::string program_json = tiramisu::auto_scheduler::evaluate_by_learning_model::get_program_json(ast);
        std::cout << program_json;
        return;
    }

    auto result = schedule_str_to_result(function_name, schedule_str, operation, buffers);
    std::cout << serialize_result(result) << std::endl;
}

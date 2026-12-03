from typing import Dict, Tuple
from pandas import DataFrame, concat
from numpy import zeros, nonzero, float64, array, where, isin
from yaml import safe_load as load_yaml
from hermes_d.config import log_message


class VerticalDelta(object):
    """
    Class to handle vertical distribution of emissions in the HERMES model.

    This class is responsible for reading vertical profiles from a YAML file, mapping them to sector information,
    and distributing emissions vertically based on the provided profiles. It also calculates vertical factors
    for each output layer and distributes emissions accordingly.

    Parameters
    ----------
    profiles_paths : str
        The path to the YAML file containing vertical profiles.
    sector_info : DataFrame
        A DataFrame containing sector information with 'P_vert' column representing vertical profiles.
    output_layers : list
        Increasing output layer upper boundaries in metres above ground. Zero is
        the implicit lower boundary; layer intervals are lower-inclusive and
        upper-exclusive: [0, output_layers[0]), then [previous_top, next_top).
    """

    def __init__(self, profiles_paths: str, sector_info: DataFrame, output_layers: list):
        self.profiles_paths = profiles_paths
        self.sector_info = sector_info
        self.output_layers = output_layers

    def initialize(self):
        """
        Initialize the VerticalDelta class by obtaining vertical profiles and calculating vertical factors.

        This method reads vertical profiles from the specified YAML file, maps them to the sector information,
        and calculates the vertical factors for each output layer based on the obtained profiles.

        Returns
        -------
        Tuple[DataFrame, Dict]
            First item is a DataFrame with the updated sector information with the 'P_vert' column mapped to unique
            profile categories.
            Second item is a dictionary with vertical profile ID as keys and numpy array as values.
            The numpy array contains the calculated vertical factors for each output layer.
        """
        vertical_profiles, mapping = self.get_vertical_profiles()
        vertical_factors = self.calculate_vertical_factors(vertical_profiles)
        self.sector_info = self.map_sector_info_p_vert(mapping)
        return self.sector_info, vertical_factors

    # noinspection DuplicatedCode
    def get_vertical_profiles(self) -> Tuple[DataFrame, Dict, Dict]:
        """
        Obtain the vertical profile for emissions and organize them into unique profiles.

        This function reads vertical profiles from a YAML file and maps them to the sector information
        based on the 'P_vert' column.

        Returns
        -------
        Tuple[Dict, Dict]
            First item is a dictionary containing duplicate vertical profiles.
            Second item is a dictionary mapping original vertical profiles to unique categories (V_xxxx).

        Raises
        ------
        KeyError
            If any 'P_vert' in sector_info is not listed in the vertical profiles.
        ValueError
            If any vertical profile has a height higher than the maximal output layer or
            if the values in the profile do not sum up to 1.

        Notes
        -----
        V_ IDs start at 0001 with a minimum four-digit width. Dictionary lookup and
        equality-based row selection do not impose a 9999-profile capacity limit.

        - If 'only_horizontal' is True, all emissions are assumed to be at the surface with a profile of 100%
          at level 0.
        - The function checks the validity of vertical profiles, ensures they sum up to 1, and maps them to unique
        categories.

        """
        vertical_profiles_path = self.profiles_paths["Vertical_profiles"]
        # Read the yaml file
        with open(vertical_profiles_path, 'r') as file:
            v_profile = load_yaml(file)["Vertical_profiles"]

        p_vert = self.sector_info["P_vert"]

        if p_vert.isna().any():
            p_vert_na = p_vert.isna()
            self.sector_info.loc[p_vert_na, "P_vert"] = "surface"
            p_vert = self.sector_info["P_vert"]
            v_profile["surface"] = {0: 1.0}
            ids = self.sector_info.index.to_frame()[p_vert_na].apply("_".join, axis=1)
            warn_msg = "WARNING: SEIE data " + " ".join(ids) + " 'P_vert' is NA. Assign it as surface."
            log_message(warn_msg, level=7)

        # Check: if P_vert are all in v_profile
        if not all(item in v_profile.keys() for item in p_vert):
            tmp = p_vert[~p_vert.isin(v_profile.keys())]
            err_msg = "P_vert " + ' '.join(tmp) + " not listed in the vertical profiles."
            raise KeyError(err_msg)

        v_profile = {key: v_profile[key] for key in p_vert if key in v_profile}
        duplicates = {}
        mapping = {}
        category_counter = 1

        for key, value in v_profile.items():
            # Check: If the heights are all below output maximal layer
            if any(key_aux > self.output_layers[-1] for key_aux in value.keys()):
                msg = "Vertical profile " + key + " has height higher than maximal output layer."
                raise ValueError(msg)

            # Check: If the values sum up to 1
            tolerance = 0.0001
            if abs(sum(value.values()) - 1) > tolerance:
                msg = "Vertical profile " + key + " doesn't sum up to 1."
                raise ValueError(msg)
            category_found = False

            # Check if the value already exists in duplicates
            for category, existing_value in duplicates.items():
                if value == existing_value:
                    mapping[key] = category
                    category_found = True
                    break

            # If value is not found in duplicates, create a new category
            if not category_found:
                category_key = f'V_{str(category_counter).zfill(4)}'
                duplicates[category_key] = value
                mapping[key] = category_key
                category_counter += 1

        return duplicates, mapping

    def map_sector_info_p_vert(self, mapping: dict) -> DataFrame:
        """
        Map the 'P_vert' column in sector_info with new vertical profile keys.

        This function maps the 'P_vert' column values in the sector_info DataFrame to new keys
        based on the provided mapping dictionary.

        Parameters
        ----------
        mapping : dict
            A dictionary mapping original vertical profile keys to new keys.

        Returns
        -------
        DataFrame
            A DataFrame containing the sector information with the 'P_vert' column updated
            with the new vertical profile keys.
        """

        self.sector_info['P_vert'] = self.sector_info['P_vert'].map(mapping)

        return self.sector_info

    def calculate_vertical_factors(self, vertical_profiles: dict):
        """
        Calculate SEIE output-layer fractions from input-profile interval overlaps.

        Parameters
        ----------
        vertical_profiles : dict
            Profile IDs mapped to ordered upper-height/fraction pairs. Each fraction
            is uniform between the preceding height (initially zero) and its key.
            A height-zero entry represents a surface fraction in output layer zero.

        Returns
        -------
        Dict
            Profile IDs mapped to normalized arrays of output-layer fractions.

        Notes
        -----
        Output layers use [bottom, top). SEIE profiles describe continuous intervals,
        not point releases at their upper heights. For output tops [100, 200, 300],
        input {100: 1.0} therefore produces [1, 0, 0]: its entire [0, 100) interval
        overlaps layer zero. An endpoint alone has no finite interval weight. LPS
        allocation instead compares each effective point height with layer tops.
        """
        result_dict = {}
        for vp_id, vp in vertical_profiles.items():

            vert_fact = zeros(len(self.output_layers))
            prev_layer = 0
            for layer, weight in vp.items():
                if weight != float(0):
                    for element in self.get_weights(prev_layer, layer, weight, self.output_layers):
                        vert_fact[element['index']] += element['weight']
                prev_layer = layer
            vert_fact = array(vert_fact, dtype=float64)

            # Normalize the overlap-based SEIE fractions; this is not point-height assignment.
            vert_fact = vert_fact / vert_fact.sum()

            result_dict[vp_id] = vert_fact

        return result_dict

    # noinspection DuplicatedCode
    @staticmethod
    def get_weights(prev_layer, layer, in_weight, output_vertical_profile):
        """
        Split a uniformly distributed SEIE interval by output-layer overlap.

        Parameters
        ----------
        prev_layer : float
            Input interval bottom in metres; initially zero.
        layer : float
            Input interval top in metres. A first entry at zero denotes surface emissions.
        in_weight : float
            Emission fraction distributed uniformly over [prev_layer, layer).
        output_vertical_profile : list
            Increasing output layer tops in metres, with zero as the implicit bottom.

        Returns
        -------
        list
            A list of dictionaries containing weights for each layer.
            Each dictionary has keys 'index' indicating the index of the layer in the output_vertical_profile
            and 'weight' indicating the weight to be distributed to that layer.

        Notes
        -----
        Contributions are proportional to overlap lengths, using [bottom, top)
        layers. A SEIE interval ending at 100 m contributes below that interface;
        it is not an LPS release at 100 m, which belongs above the interface.
        Splitting exactly at an input bottom can emit a zero-weight boundary segment;
        that segment carries no emissions and preserves the existing layer indexing.
        """

        # Split intervals at output interfaces; shared endpoints add no interval length.
        output_vertical_profile_aux = [s for s in output_vertical_profile if s >= prev_layer]
        output_vertical_profile_aux = [s for s in output_vertical_profile_aux if s < layer]
        output_vertical_profile_aux = [prev_layer] + output_vertical_profile_aux + [layer]

        index = len([s for s in output_vertical_profile if s < prev_layer])
        if layer == prev_layer:  # A height-zero profile entry represents surface emissions.
            weight_list = [{'index': 0, 'weight': in_weight}]
        else:
            origin_diff_factor = in_weight / (layer - prev_layer)
            weight_list = []
            for i in range(len(output_vertical_profile_aux) - 1):
                weight = (abs(output_vertical_profile_aux[i] - output_vertical_profile_aux[i + 1])) * origin_diff_factor
                weight_list.append({'index': index, 'weight': weight})
                index += 1

        return weight_list


def distribute_seie_vertically(vertical_factors: Dict, emissions: DataFrame, output_layers: list,
                               pollutants: list) -> DataFrame:
    """
    Apply overlap-derived vertical profile fractions to regional SEIE emissions.

    Parameters
    ----------
    vertical_factors : Dict
        A dictionary containing the weight for each level. The keys represent different profiles,
        and the values are lists of factors corresponding to each output layer.
    emissions : DataFrame
        A DataFrame containing sector information with emissions data.
        The DataFrame must have a 'P_vert' column to identify profiles.
    output_layers : list
        Increasing output layer tops in metres, defining [bottom, top) intervals.
    pollutants : list
        A list of pollutants to which the vertical distribution factors will be applied.

    Returns
    -------
    DataFrame
        Regional records replicated over nonzero profile levels, with pollutant
        amounts multiplied by the corresponding fraction. P_vert is removed;
        pollutant identities and units are unchanged.

    Notes
    -----
    This applies already calculated SEIE interval-overlap factors; it does not assign
    each input-profile upper height to a point layer. With tops [100, 200, 300], a
    uniform [0, 100) SEIE profile is entirely in layer zero. LPS at effective height
    100 m belongs to layer one; the methods describe different physical inputs.
    """

    emissions["level"] = 0
    for prof, factor in vertical_factors.items():
        nonzero_len = len(nonzero(factor)[0])
        row_to_replicate = emissions.loc[emissions["P_vert"] == prof].reset_index()
        repeated_row = row_to_replicate.loc[row_to_replicate.index.repeat(nonzero_len)]

        # Fill the level column and multiply emissions by factor
        count = 0
        for ind in range(len(output_layers)):
            if factor[ind] != 0:
                row_inds = [i for i in range(count, repeated_row.shape[0] - nonzero_len + count + 1, nonzero_len)]
                repeated_row.iloc[row_inds, where(repeated_row.columns == "level")[0]] = ind
                repeated_row.iloc[row_inds, where(isin(repeated_row.columns, pollutants))[0]] *= factor[ind]
                count += 1

        repeated_row = repeated_row.set_index(["SNAP_activity", "NUTS2_code"])
        emissions = concat([emissions.loc[emissions["P_vert"] != prof], repeated_row])

    # Remove P_vert column
    emissions = emissions.drop(columns='P_vert')

    return emissions


def distribute_point_sources_vertically(emissions: DataFrame, output_layers: list) -> DataFrame:
    """
    Assign in-domain point sources to half-open vertical layers.

    Effective source height is ``height * plume_rise_factor``. The output
    domain extends from zero (included) to ``output_layers[-1]`` (excluded).
    Only sources in that interval are retained. Sources at or above the top,
    below zero, or with an undefined effective height are excluded together
    with their emissions; they are not clipped into a boundary layer and do
    not cause an above-domain error. A warning identifies every excluded
    source by ``Code`` (or its row index when absent), its effective height
    and the selected domain bounds, making the omitted emissions explicit.

    Layers are numbered from zero: ``[0, output_layers[0])``, followed by
    ``[output_layers[i - 1], output_layers[i])``. A source exactly on an
    interior interface belongs to the layer above that interface. Selecting
    a single shallow layer therefore retains only sources whose effective
    heights lie inside that surface layer.

    Unlike a continuous SEIE interval ending at 100 m, an LPS with effective height
    exactly 100 m is a point release. For output tops [100, 200, 300], it belongs
    to layer one [100, 200); SEIE uniformly spread over [0, 100) belongs entirely
    to layer zero. Domain-top exclusion is a separate case from interior interfaces.

    Parameters
    ----------
    emissions : DataFrame
        Point-source records with ``height`` and ``plume_rise_factor`` columns.
        Heights and output boundaries must use the same vertical reference
        and units. The input table is not modified.
    output_layers : list
        Nonempty, strictly increasing positive upper layer boundaries.

    Returns
    -------
    DataFrame
        A copy of the retained source records, preserving their index and
        emission values, with integer ``level`` indices. The ``height`` and
        ``plume_rise_factor`` columns are removed. The result can be empty
        when no source falls within the selected vertical domain. Excluded
        emissions are not redistributed among retained sources.

    Warns
    -----
    UserWarning
        If sources are excluded. The configured HERMES warning logger identifies
        their codes (or row indices), effective heights and domain bounds, and
        states that their emissions are omitted rather than redistributed.
    """
    effective_height = emissions['height'] * emissions['plume_rise_factor']

    # Explicitly exclude sources outside [0, domain_top), including the top
    # itself, instead of relying on missing levels being dropped by groupby.
    in_domain = (effective_height >= 0) & (effective_height < output_layers[-1])
    if (~in_domain).any():
        excluded_sources = []
        for (source_index, source), height in zip(
                emissions.loc[~in_domain].iterrows(), effective_height.loc[~in_domain]):
            source_id = source.get('Code', source_index)
            excluded_sources.append(f"Code={source_id!r}, effective height={height}")
        log_message(
            f"Point-source emissions excluded from vertical domain [0, {output_layers[-1]}): "
            "effective heights are outside the domain or undefined. These emissions are omitted, "
            "not redistributed to other layers. Excluded sources: " + '; '.join(excluded_sources),
            level=7,
        )
    emissions = emissions.loc[in_domain].copy()

    def map_level(height):
        # The domain filter guarantees an upper boundary for every retained
        # source; strict comparison assigns interior interfaces upward.
        """
        Map one retained effective height to its zero-based vertical layer.

        Parameters
        ----------
        height : float
            Effective height already filtered into the half-open output domain.

        Returns
        -------
        int
            First layer whose upper boundary exceeds the height. An interior interface
            belongs to the layer above it; the caller excludes the domain top.
        """
        for level, upper_boundary in enumerate(output_layers):
            # The first strictly greater top implements [bottom, top) for a point release.
            if height < upper_boundary:
                return level

    emissions['level'] = effective_height.loc[in_domain].map(map_level).astype(int)
    return emissions.drop(columns=['height', 'plume_rise_factor'])

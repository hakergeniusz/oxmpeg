//! Functional filter graph.
//!
//! Port of the graph-level logic in FFmpeg's `libavfilter/avfilter.c`,
//! `libavfilter/avfiltergraph.c`, `libavfilter/buffersrc.c` and
//! `libavfilter/buffersink.c`: nodes are created from the filter registry,
//! pads are validated and linked, frames travel through per-link queues and
//! are transformed by each node's `filter_frame`.
//!
//! The frozen `oxmpeg_filter::graph::FilterGraph` stub in the framework crate
//! is intentionally left untouched; this module owns a fully functional
//! `Graph` type instead.

use std::collections::{HashSet, VecDeque};

use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::Frame;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_filter::Filter;
use oxmpeg_filter::formats::{FilterFormats, FilterGeometry, FormatsConfig};
use oxmpeg_filter::graph::FilterLinkConfig;
use oxmpeg_filter::registry::{filters, find_filter_by_name};

use crate::convert;

/// Identifier of a node within a [`Graph`].
pub type NodeId = usize;
/// Identifier of a link within a [`Graph`].
pub type LinkId = usize;

/// Upper bound on `filter_frame` calls in one [`Graph::run`] invocation.
///
/// FFmpeg relies on `ff_filter_graph_run_once` repeatedly making progress;
/// a oxmpeg graph has no scheduler, so a hard budget keeps a misbehaving
/// filter from hanging the caller forever.
const MAX_RUN_STEPS: usize = 1_000_000;

/// A link and the frames waiting on it.
///
/// FFmpeg keeps a `FFFrameQueue` inside every `FilterLinkInternal`; here the
/// queue lives alongside the link configuration.
#[derive(Debug)]
pub struct Link {
    pub src_node: NodeId,
    pub src_pad: usize,
    pub dst_node: NodeId,
    pub dst_pad: usize,
    pub config: FilterLinkConfig,
    pub queue: VecDeque<Frame>,
}

impl Link {
    /// Number of frames currently queued on this link.
    pub fn queued_frames(&self) -> usize {
        self.queue.len()
    }
}

/// A filter instance inside a [`Graph`].
pub struct Node {
    /// Unique instance name, matching FFmpeg's `AVFilterContext.name`.
    pub instance_name: String,
    /// Name of the registered filter this instance was created from.
    pub filter_name: String,
    pub filter: Box<dyn Filter>,
    pub input_links: Vec<LinkId>,
    pub output_links: Vec<LinkId>,
    /// Frames injected at a source node (it has no input pads to receive them).
    pending: VecDeque<Frame>,
}

/// A directed filter graph built from registered filters.
///
/// Lifecycle mirrors FFmpeg:
/// - `add_*` builds the graph (`avfilter_graph_alloc`/`avfilter_graph_create_filter`/`avfilter_link`)
/// - [`Graph::config`] validates pads and activates filters (`avfilter_graph_config`)
/// - [`Graph::push`] feeds a source (`av_buffersrc_add_frame`)
/// - [`Graph::run`] pumps queued frames (`ff_filter_graph_run_once`)
/// - [`Graph::pull`] collects sink output (`av_buffersink_get_frame`)
pub struct Graph {
    nodes: Vec<Node>,
    links: Vec<Link>,
    /// Per-node format configuration produced by [`Filter::query_formats`]
    /// during [`Graph::config`].
    node_formats: Vec<FormatsConfig>,
    /// Format negotiated on each link, parallel to `links`.
    link_formats: Vec<Option<FilterFormats>>,
    /// Geometry negotiated on each link, parallel to `links`.
    link_geometries: Vec<Option<FilterGeometry>>,
    /// Frames produced by nodes with no output links (graph sinks).
    output_queue: VecDeque<Frame>,
    /// Number of conversion filters inserted during negotiation, used for
    /// their `auto_<name>_<n>` instance names (FFmpeg's `converter_count`).
    converter_count: usize,
    /// Whether negotiation may insert conversion filters (FFmpeg's
    /// `disable_auto_convert` inverted).
    auto_convert: bool,
    active: bool,
    eof: bool,
}

impl Default for Graph {
    fn default() -> Self {
        Self::new()
    }
}

impl Graph {
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            links: Vec::new(),
            node_formats: Vec::new(),
            link_formats: Vec::new(),
            link_geometries: Vec::new(),
            output_queue: VecDeque::new(),
            converter_count: 0,
            auto_convert: true,
            active: false,
            eof: false,
        }
    }

    /// Number of registered filters visible to the node registry.
    ///
    /// Equivalent to iterating FFmpeg's filter registry.
    pub fn nb_registered_filters() -> usize {
        filters().count()
    }

    /// Add an instance of a caller-supplied filter.
    ///
    /// FFmpeg requires every filter instance in a graph to have a unique
    /// name; enforce the same rule here.
    pub fn add_node(
        &mut self,
        instance_name: impl Into<String>,
        filter: Box<dyn Filter>,
    ) -> Result<NodeId> {
        let instance_name = instance_name.into();
        if self.node_id_by_name(&instance_name).is_some() {
            return Err(Error::Other(format!(
                "filter instance '{instance_name}' already exists in the graph"
            )));
        }
        let filter_name = filter.descriptor().name.to_owned();
        let formats = FormatsConfig::from_descriptor(filter.descriptor());
        let id = self.nodes.len();
        self.nodes.push(Node {
            instance_name,
            filter_name,
            filter,
            input_links: Vec::new(),
            output_links: Vec::new(),
            pending: VecDeque::new(),
        });
        self.node_formats.push(formats);
        Ok(id)
    }

    /// Add an instance of a filter looked up by its registered name.
    ///
    /// This is the node-registry path: `find_filter_by_name` maps a name to a
    /// `FilterFactory`, whose `create()` builds the instance.
    pub fn add_node_by_name(
        &mut self,
        instance_name: impl Into<String>,
        filter_name: &str,
    ) -> Result<NodeId> {
        self.add_node_with_options(instance_name, filter_name, &[])
    }

    /// Add an instance whose private options are applied by the factory.
    ///
    /// FFmpeg applies options with `av_opt_set()` before
    /// `avfilter_graph_config()`; here the factory's
    /// [`oxmpeg_filter::registry::FilterFactory::create_with_options`] receives
    /// the same name/value pairs.
    pub fn add_node_with_options(
        &mut self,
        instance_name: impl Into<String>,
        filter_name: &str,
        options: &[(&str, &str)],
    ) -> Result<NodeId> {
        let factory = find_filter_by_name(filter_name)
            .ok_or_else(|| Error::Other(format!("no such filter: '{filter_name}'")))?;
        self.add_node(instance_name, factory.create_with_options(options)?)
    }

    /// Look up a node by its instance name.
    pub fn node_id_by_name(&self, instance_name: &str) -> Option<NodeId> {
        self.nodes
            .iter()
            .position(|n| n.instance_name == instance_name)
    }

    /// Connect output pad `src_pad` of `src` to input pad `dst_pad` of `dst`.
    ///
    /// Validation follows FFmpeg's `avfilter_link` (libavfilter/avfilter.c:149):
    /// pad indices must be in range, a pad may only be linked once, media
    /// types must match, and the graph must stay acyclic.
    pub fn link(
        &mut self,
        src: NodeId,
        src_pad: usize,
        dst: NodeId,
        dst_pad: usize,
        config: FilterLinkConfig,
    ) -> Result<LinkId> {
        let Some(src_desc) = self.nodes.get(src).map(|n| n.filter.descriptor()) else {
            return Err(Error::Other(format!("no such source node: {src}")));
        };
        let Some(dst_desc) = self.nodes.get(dst).map(|n| n.filter.descriptor()) else {
            return Err(Error::Other(format!("no such destination node: {dst}")));
        };

        // FFmpeg: if (src->nb_outputs <= srcpad || dst->nb_inputs <= dstpad ||
        //             src->outputs[srcpad] || dst->inputs[dstpad])
        //             return AVERROR(EINVAL);
        if src_pad >= src_desc.outputs.len() {
            return Err(Error::Other(format!(
                "output pad {src_pad} out of range for filter '{}'",
                src_desc.name
            )));
        }
        if dst_pad >= dst_desc.inputs.len() {
            return Err(Error::Other(format!(
                "input pad {dst_pad} out of range for filter '{}'",
                dst_desc.name
            )));
        }
        if self
            .links
            .iter()
            .any(|l| l.src_node == src && l.src_pad == src_pad)
        {
            return Err(Error::Other(format!(
                "output pad {src_pad} of '{}' is already linked",
                self.nodes[src].instance_name
            )));
        }
        if self
            .links
            .iter()
            .any(|l| l.dst_node == dst && l.dst_pad == dst_pad)
        {
            return Err(Error::Other(format!(
                "input pad {dst_pad} of '{}' is already linked",
                self.nodes[dst].instance_name
            )));
        }

        // FFmpeg: if (src->output_pads[srcpad].type != dst->input_pads[dstpad].type)
        //             return AVERROR(EINVAL);
        let src_type = src_desc.outputs[src_pad].media_type;
        let dst_type = dst_desc.inputs[dst_pad].media_type;
        if src_type != dst_type {
            return Err(Error::Other(format!(
                "media type mismatch between '{}' output pad {src_pad} ({src_type}) and '{}' input pad {dst_pad} ({dst_type})",
                self.nodes[src].instance_name, self.nodes[dst].instance_name
            )));
        }
        if config.media_type != src_type {
            return Err(Error::Other(format!(
                "link media type ({}) does not match output pad type ({src_type})",
                config.media_type
            )));
        }

        // A cycle would never drain with this graph's pull-based run loop.
        if src == dst || self.reaches(dst, src) {
            return Err(Error::Other(
                "filter graph must not contain cycles".to_owned(),
            ));
        }

        let id = self.links.len();
        self.links.push(Link {
            src_node: src,
            src_pad,
            dst_node: dst,
            dst_pad,
            config,
            queue: VecDeque::new(),
        });
        self.nodes[src].output_links.push(id);
        self.nodes[dst].input_links.push(id);
        self.link_formats.push(None);
        self.link_geometries.push(None);
        Ok(id)
    }

    /// Convenience wrapper around [`Graph::link`] using instance names and
    /// pad indices (FFmpeg's graph parser produces exactly this kind of spec).
    pub fn link_by_names(
        &mut self,
        src: &str,
        src_pad: usize,
        dst: &str,
        dst_pad: usize,
        config: FilterLinkConfig,
    ) -> Result<LinkId> {
        let src_id = self
            .node_id_by_name(src)
            .ok_or_else(|| Error::Other(format!("no such filter instance: '{src}'")))?;
        let dst_id = self
            .node_id_by_name(dst)
            .ok_or_else(|| Error::Other(format!("no such filter instance: '{dst}'")))?;
        self.link(src_id, src_pad, dst_id, dst_pad, config)
    }

    /// True when `from` can reach `target` by following existing links.
    fn reaches(&self, from: NodeId, target: NodeId) -> bool {
        let mut stack = vec![from];
        let mut seen = HashSet::new();
        while let Some(node) = stack.pop() {
            if node == target {
                return true;
            }
            if !seen.insert(node) {
                continue;
            }
            for &link_id in &self.nodes[node].output_links {
                stack.push(self.links[link_id].dst_node);
            }
        }
        false
    }

    /// Check that every pad of every node is connected.
    ///
    /// Direct port of `graph_check_validity` (libavfilter/avfiltergraph.c:232).
    pub fn validate(&self) -> Result<()> {
        for node in &self.nodes {
            let desc = node.filter.descriptor();
            for (pad, expected) in desc.inputs.iter().enumerate() {
                if !self
                    .links
                    .iter()
                    .any(|l| l.dst_node == self.node_index(node) && l.dst_pad == pad)
                {
                    return Err(Error::Other(format!(
                        "input pad \"{}\" with type {} of filter instance \"{}\" not connected to any source",
                        expected.name, expected.media_type, node.instance_name
                    )));
                }
            }
            for (pad, expected) in desc.outputs.iter().enumerate() {
                if !self
                    .links
                    .iter()
                    .any(|l| l.src_node == self.node_index(node) && l.src_pad == pad)
                {
                    return Err(Error::Other(format!(
                        "output pad \"{}\" with type {} of filter instance \"{}\" not connected to any destination",
                        expected.name, expected.media_type, node.instance_name
                    )));
                }
            }
        }
        Ok(())
    }

    /// Helper for `validate`: index of a node inside `self.nodes`.
    fn node_index(&self, node: &Node) -> NodeId {
        self.nodes
            .iter()
            .position(|n| std::ptr::eq(n, node))
            .expect("node belongs to this graph")
    }

    /// Validate the graph, negotiate formats and activate all filters
    /// (FFmpeg's `avfilter_graph_config`).
    pub fn config(&mut self) -> Result<()> {
        self.validate()?;
        self.query_formats()?;
        self.activate()
    }

    /// Call every node's [`Filter::query_formats`], merge the resulting lists
    /// on each link, and auto-insert conversion filters where two ends have no
    /// common format.
    ///
    /// This ports the two phases of FFmpeg's `avfilter_graph_config()`:
    /// the `query_formats()` callbacks fill `cfg_in`/`cfg_out`, then
    /// `ff_filter_graph_config_links()` narrows both ends of every link to the
    /// intersection. When the intersection is empty, FFmpeg's negotiation
    /// inserts the merger's conversion filter (`scale` for pixel formats,
    /// `aresample` for audio) between the two filters and retries; the same
    /// happens here (libavfilter/formats.c, `AVFilterFormatsMerger`).
    /// Both per-node and per-link results are retained for inspection by
    /// [`Self::node_formats`] and [`Self::link_formats`].
    pub fn query_formats(&mut self) -> Result<()> {
        self.query_node_formats()?;

        // FFmpeg jumps back to `retry` after inserting a conversion filter.
        // The bound stops a pathological graph from looping forever.
        const MAX_CONVERSIONS: usize = 64;
        let mut conversions = 0;
        loop {
            // FFmpeg's avfilter_config_links(): a filter that keeps its input
            // geometry hands it to its outputs, so a frame size travels along
            // the chain before the next link is checked.
            self.propagate_geometry();
            let Some(link) = self.first_unresolved_link()? else {
                break;
            };
            if !self.auto_convert {
                let link = &self.links[link];
                return Err(Error::Other(format!(
                    "The filters '{}' and '{}' do not have a common format or geometry and \
                     automatic conversion is disabled.",
                    self.nodes[link.src_node].instance_name,
                    self.nodes[link.dst_node].instance_name
                )));
            }
            if conversions >= MAX_CONVERSIONS {
                return Err(Error::Other(format!(
                    "format negotiation did not converge after {MAX_CONVERSIONS} conversion filters"
                )));
            }
            self.insert_conversion_filter(link)?;
            conversions += 1;
        }

        let mut resolved_formats = Vec::with_capacity(self.links.len());
        let mut resolved_geometry = Vec::with_capacity(self.links.len());
        for (index, link) in self.links.iter().enumerate() {
            let src_cfg = self
                .node_formats
                .get(link.src_node)
                .ok_or(Error::InvalidArgument)?;
            let dst_cfg = self
                .node_formats
                .get(link.dst_node)
                .ok_or(Error::InvalidArgument)?;
            let formats = src_cfg
                .negotiate_with(link.src_pad, dst_cfg, link.dst_pad)
                .map_err(|e| {
                    Error::Other(format!(
                        "link {index} ({}:{} -> {}:{}): {e}",
                        self.nodes[link.src_node].instance_name,
                        link.src_pad,
                        self.nodes[link.dst_node].instance_name,
                        link.dst_pad,
                    ))
                })?;
            let geometry = src_cfg
                .negotiate_geometry_with(link.src_pad, dst_cfg, link.dst_pad)
                .map_err(|e| {
                    Error::Other(format!(
                        "link {index} ({}:{} -> {}:{}): {e}",
                        self.nodes[link.src_node].instance_name,
                        link.src_pad,
                        self.nodes[link.dst_node].instance_name,
                        link.dst_pad,
                    ))
                })?
                .ok_or_else(|| {
                    Error::Other(format!(
                        "link {index} ({}:{} -> {}:{}): no common geometry",
                        self.nodes[link.src_node].instance_name,
                        link.src_pad,
                        self.nodes[link.dst_node].instance_name,
                        link.dst_pad,
                    ))
                })?;
            resolved_formats.push(formats);
            resolved_geometry.push(geometry);
        }

        for (link, formats) in self.links.iter().zip(&resolved_formats) {
            if let Some(pad) = self.node_formats[link.src_node]
                .outputs
                .get_mut(link.src_pad)
            {
                pad.formats = formats.clone();
            }
            if let Some(pad) = self.node_formats[link.dst_node]
                .inputs
                .get_mut(link.dst_pad)
            {
                pad.formats = formats.clone();
            }
        }
        self.link_formats = resolved_formats.into_iter().map(Some).collect();
        self.link_geometries = resolved_geometry.into_iter().map(Some).collect();
        Ok(())
    }

    /// Merge geometry along links and hand it to pass-through filters.
    ///
    /// FFmpeg's `avfilter_config_links()` copies `width`/`height` from a
    /// filter's input link to its output link unless the filter's
    /// `config_props()` sets them itself. Here the same happens on the pad
    /// constraints: an unconstrained output pad adopts the geometry of the
    /// first input link whose two ends agree, transformed by
    /// [`Filter::transform_geometry`]. Iterating to a fixed point lets one
    /// value travel the whole chain; the graph is acyclic, so it terminates.
    fn propagate_geometry(&mut self) {
        let mut changed = true;
        while changed {
            changed = false;
            for node_id in 0..self.nodes.len() {
                let Some(input_geometry) = self.nodes[node_id]
                    .input_links
                    .iter()
                    .filter_map(|&link_id| self.current_link_geometry(link_id))
                    .next()
                else {
                    continue;
                };
                let transformed = self.nodes[node_id]
                    .filter
                    .transform_geometry(input_geometry);
                if transformed.is_any() {
                    continue;
                }
                for &link_id in &self.nodes[node_id].output_links {
                    let out_pad = self.links[link_id].src_pad;
                    let pad = &mut self.node_formats[node_id].outputs[out_pad];
                    let before = pad.geometry;
                    pad.geometry.fill_missing(transformed);
                    changed |= pad.geometry != before;
                }
            }
        }
    }

    /// Geometry the two ends of `link_id` currently agree on.
    ///
    /// `None` when the ends contradict each other (a scaler is needed) or
    /// when the link does not exist.
    fn current_link_geometry(&self, link_id: LinkId) -> Option<FilterGeometry> {
        let link = self.links.get(link_id)?;
        let src_pad = self
            .node_formats
            .get(link.src_node)?
            .outputs
            .get(link.src_pad)?;
        let dst_pad = self
            .node_formats
            .get(link.dst_node)?
            .inputs
            .get(link.dst_pad)?;
        src_pad.geometry.intersect(&dst_pad.geometry)
    }

    /// Run every node's `query_formats` against a fresh pad configuration.
    fn query_node_formats(&mut self) -> Result<()> {
        for (node, cfg) in self.nodes.iter_mut().zip(self.node_formats.iter_mut()) {
            *cfg = FormatsConfig::from_descriptor(node.filter.descriptor());
            node.filter.query_formats(cfg)?;
        }
        Ok(())
    }

    /// First link whose two ends cannot be merged, i.e. the case where
    /// FFmpeg's merger `can_merge` callback returns 0 and a conversion filter
    /// is needed.
    ///
    /// A link is unresolved when the format lists have no entry in common, or
    /// (video only) when both ends fix a dimension to different values.
    fn first_unresolved_link(&self) -> Result<Option<LinkId>> {
        for (index, link) in self.links.iter().enumerate() {
            let src_pad = self
                .node_formats
                .get(link.src_node)
                .and_then(|cfg| cfg.outputs.get(link.src_pad))
                .ok_or(Error::InvalidArgument)?;
            let dst_pad = self
                .node_formats
                .get(link.dst_node)
                .and_then(|cfg| cfg.inputs.get(link.dst_pad))
                .ok_or(Error::InvalidArgument)?;
            if src_pad.formats.intersect(&dst_pad.formats).is_empty() {
                return Ok(Some(index));
            }
            if src_pad.media_type == MediaType::Video
                && src_pad.geometry.intersect(&dst_pad.geometry).is_none()
            {
                return Ok(Some(index));
            }
        }
        Ok(None)
    }

    /// Split `link` by inserting a conversion filter, like FFmpeg's
    /// `avfilter_insert_filter()` called from `query_formats()`.
    ///
    /// The converter is chosen from the two ends' current lists: `scale` for
    /// video pixel formats, `aresample` for audio. Unlike FFmpeg there is no
    /// registry lookup: both converters are registered by this crate, so they
    /// are always present.
    fn insert_conversion_filter(&mut self, link_id: LinkId) -> Result<NodeId> {
        let link = self.links.get(link_id).ok_or(Error::InvalidArgument)?;
        let (src_node, src_pad) = (link.src_node, link.src_pad);
        let (dst_node, dst_pad) = (link.dst_node, link.dst_pad);
        let config = link.config.clone();
        // The two ends' current format lists decide which converter is needed.
        let src_formats = self.node_formats[src_node].outputs[src_pad].formats.clone();
        let dst_formats = self.node_formats[dst_node].inputs[dst_pad].formats.clone();
        let src_name = self.nodes[src_node].instance_name.clone();
        let dst_name = self.nodes[dst_node].instance_name.clone();
        let no_conversion = || {
            Error::Other(format!(
                "impossible to convert between the formats supported by the filter \
                 '{src_name}' and the filter '{dst_name}'"
            ))
        };

        // A scaler can satisfy both ends of a geometry mismatch: its output
        // takes the downstream requirement and keeps upstream dimensions the
        // downstream leaves open (FFmpeg's scale defaults to the input size
        // for unset w/h). Only the downstream SAR is a negotiated target; an
        // upstream SAR is not copied to the output because scale recomputes it
        // from the input SAR and the size change (vf_scale.c config_props()).
        let src_geometry = self.node_formats[src_node].outputs[src_pad].geometry;
        let dst_geometry = self.node_formats[dst_node].inputs[dst_pad].geometry;
        let target_geometry = dst_geometry.or(src_geometry);

        let (filter_name, filter): (&str, Box<dyn Filter>) = match config.media_type {
            MediaType::Video => {
                let dst_format = if src_formats.intersect(&dst_formats).is_empty() {
                    Some(
                        convert::choose_pixel_conversion(&src_formats, &dst_formats)
                            .map(|(_, out_fmt)| out_fmt)
                            .ok_or_else(no_conversion)?,
                    )
                } else {
                    None
                };
                (
                    "scale",
                    Box::new(convert::ScaleFilter::new(
                        dst_format,
                        target_geometry.width,
                        target_geometry.height,
                        dst_geometry.sample_aspect_ratio,
                    )),
                )
            }
            MediaType::Audio => {
                let out_fmt =
                    convert::choose_sample_format(&dst_formats).ok_or_else(no_conversion)?;
                // Audio link time bases are 1/sample_rate in FFmpeg; use the
                // destination's as the rate this converter must produce.
                let out_rate = convert::sample_rate_hint(
                    config.media_type,
                    config.time_base.num,
                    config.time_base.den,
                );
                (
                    "aresample",
                    Box::new(convert::AResampleFilter::new(Some(out_fmt), out_rate)),
                )
            }
            media_type => {
                return Err(Error::Other(format!(
                    "no conversion filter for {media_type} links"
                )));
            }
        };

        let instance_name = format!("auto_{filter_name}_{}", self.converter_count);
        self.converter_count += 1;
        let node_id = self.add_node(instance_name, filter)?;
        {
            let cfg = &mut self.node_formats[node_id];
            *cfg = FormatsConfig::from_descriptor(self.nodes[node_id].filter.descriptor());
            self.nodes[node_id].filter.query_formats(cfg)?;
        }

        // Rewire the original link to feed the converter's input pad, then add
        // a new link from its output pad to the original destination. This is
        // FFmpeg's avfilter_insert_filter(): the existing link keeps its
        // properties and is re-hooked to the new filter.
        self.nodes[dst_node].input_links.retain(|&id| id != link_id);
        self.links[link_id].dst_node = node_id;
        self.links[link_id].dst_pad = 0;
        self.nodes[node_id].input_links.push(link_id);
        self.link_formats[link_id] = None;
        self.link(node_id, 0, dst_node, dst_pad, config)?;
        Ok(node_id)
    }

    /// Format configuration of node `node`, available after [`Self::config`].
    pub fn node_formats(&self, node: NodeId) -> Option<&FormatsConfig> {
        self.node_formats.get(node)
    }

    /// Format negotiated on link `link`, available after [`Self::config`].
    pub fn link_formats(&self, link: LinkId) -> Option<&FilterFormats> {
        self.link_formats.get(link)?.as_ref()
    }

    /// Geometry negotiated on link `link`, available after [`Self::config`].
    pub fn link_geometry(&self, link: LinkId) -> Option<&FilterGeometry> {
        self.link_geometries.get(link)?.as_ref()
    }

    /// Activate every filter instance once.
    pub fn activate(&mut self) -> Result<()> {
        for node in &mut self.nodes {
            node.filter.activate()?;
        }
        self.active = true;
        Ok(())
    }

    pub fn is_active(&self) -> bool {
        self.active
    }

    /// Enable or disable automatic conversion-filter insertion during format
    /// negotiation.
    ///
    /// This is FFmpeg's `avfilter_graph_set_auto_convert()` (the
    /// `disable_auto_convert` flag): with conversion disabled, two linked pads
    /// without a common format fail negotiation instead of getting a `scale` /
    /// `aresample` filter inserted between them.
    pub fn set_auto_convert(&mut self, enabled: bool) {
        self.auto_convert = enabled;
    }

    pub fn nb_nodes(&self) -> usize {
        self.nodes.len()
    }

    pub fn nb_links(&self) -> usize {
        self.links.len()
    }

    /// Read-only view of the nodes, in insertion order.
    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    /// Read-only view of the links, in creation order.
    pub fn links(&self) -> &[Link] {
        &self.links
    }

    pub fn link_queued_frames(&self, link_id: LinkId) -> Result<usize> {
        self.links
            .get(link_id)
            .map(Link::queued_frames)
            .ok_or(Error::InvalidArgument)
    }

    /// Number of frames waiting to be collected at the graph sinks.
    pub fn output_len(&self) -> usize {
        self.output_queue.len()
    }

    /// Inject a frame at a source node (a node with no input pads).
    ///
    /// Mirrors `av_buffersrc_add_frame`: the frame is queued at the source and
    /// will be forwarded by the next [`Graph::run`].
    pub fn push(&mut self, node_id: NodeId, frame: Frame) -> Result<()> {
        let node = self.nodes.get_mut(node_id).ok_or(Error::InvalidArgument)?;
        if !node.filter.descriptor().inputs.is_empty() {
            return Err(Error::Other(format!(
                "node '{}' is not a source (it has input pads)",
                node.instance_name
            )));
        }
        let expected = node.filter.descriptor().outputs[0].media_type;
        let actual = media_type_of(&frame);
        if expected != actual {
            return Err(Error::Other(format!(
                "media type mismatch: source '{}' produces {expected}, frame is {actual}",
                node.instance_name
            )));
        }
        node.pending.push_back(frame);
        Ok(())
    }

    /// Find a node with at least one frame ready to process.
    fn find_ready_node(&self) -> Option<NodeId> {
        for (id, node) in self.nodes.iter().enumerate() {
            if node.filter.descriptor().inputs.is_empty() {
                if !node.pending.is_empty() {
                    return Some(id);
                }
            } else if node
                .input_links
                .iter()
                .any(|&link_id| !self.links[link_id].queue.is_empty())
            {
                return Some(id);
            }
        }
        None
    }

    /// Take the frames queued on the inputs of `node_id`, one slot per input
    /// pad in pad order.
    ///
    /// A slot is `None` when that pad has nothing queued. The whole vector is
    /// `None` when no input has a frame, so the node is not ready. Multi-input
    /// filters receive partially filled vectors and buffer what they cannot
    /// pair yet (FFmpeg's framesync keeps the same per-input queues).
    fn take_input_frames(&mut self, node_id: NodeId) -> Option<Vec<Option<Frame>>> {
        if self.nodes[node_id].filter.descriptor().inputs.is_empty() {
            return self.nodes[node_id]
                .pending
                .pop_front()
                .map(|frame| vec![Some(frame)]);
        }
        let nb_inputs = self.nodes[node_id].filter.descriptor().inputs.len();
        let input_links = self.nodes[node_id].input_links.clone();
        let mut frames: Vec<Option<Frame>> = vec![None; nb_inputs];
        let mut any = false;
        for link_id in input_links {
            let link = &mut self.links[link_id];
            if let Some(frame) = link.queue.pop_front()
                && let Some(slot) = frames.get_mut(link.dst_pad)
            {
                *slot = Some(frame);
                any = true;
            }
        }
        any.then_some(frames)
    }

    /// Route the frames returned by `filter_frame` downstream.
    ///
    /// `Filter::filter_frame` returns an unlabelled `Vec<Frame>`, so when a
    /// node has several output links the frames are distributed round-robin;
    /// a node with no output links is a graph sink and its frames are queued
    /// for [`Graph::pull`].
    fn route_outputs(&mut self, node_id: NodeId, frames: Vec<Frame>) {
        let output_links = self.nodes[node_id].output_links.clone();
        if output_links.is_empty() {
            self.output_queue.extend(frames);
            return;
        }
        for (i, frame) in frames.into_iter().enumerate() {
            let link_id = output_links[i % output_links.len()];
            self.links[link_id].queue.push_back(frame);
        }
    }

    /// Pump all queued frames through the graph until no node can make
    /// progress. Returns the number of `filter_frame` calls made.
    pub fn run(&mut self) -> Result<usize> {
        if !self.active {
            self.activate()?;
        }
        let mut processed = 0usize;
        while let Some(node_id) = self.find_ready_node() {
            let Some(mut frames) = self.take_input_frames(node_id) else {
                continue;
            };
            let outputs = self.nodes[node_id].filter.filter_frames(&mut frames)?;
            self.route_outputs(node_id, outputs);
            processed += 1;
            if processed >= MAX_RUN_STEPS {
                return Err(Error::Other(format!(
                    "filter graph exceeded {MAX_RUN_STEPS} processing steps"
                )));
            }
        }
        Ok(processed)
    }

    /// Inject one frame at the graph's single source, run, and return all
    /// frames that reached a sink.
    ///
    /// Convenience for the common linear-chain case.
    pub fn process(&mut self, frame: Frame) -> Result<Vec<Frame>> {
        let sources: Vec<NodeId> = self
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.filter.descriptor().inputs.is_empty())
            .map(|(id, _)| id)
            .collect();
        if sources.len() != 1 {
            return Err(Error::Other(format!(
                "process() requires exactly one source node, found {}",
                sources.len()
            )));
        }
        self.push(sources[0], frame)?;
        self.run()?;
        Ok(self.drain())
    }

    /// Inject one frame at a specific source node, run the graph and return
    /// every frame that reached a sink.
    ///
    /// Like [`Self::process`] but for graphs with several sources: the caller
    /// picks which source (input pad set) receives the frame.
    pub fn process_at(&mut self, source: NodeId, frame: Frame) -> Result<Vec<Frame>> {
        self.push(source, frame)?;
        self.run()?;
        Ok(self.drain())
    }

    /// Take the next frame produced by a graph sink.
    ///
    /// `Error::Again` means no frame is available yet (FFmpeg's
    /// `av_buffersink_get_frame` returns `EAGAIN`); after [`Graph::close`]
    /// it returns `Error::Eof` instead.
    pub fn pull(&mut self) -> Result<Frame> {
        match self.output_queue.pop_front() {
            Some(frame) => Ok(frame),
            None if self.eof => Err(Error::Eof),
            None => Err(Error::Again),
        }
    }

    /// Remove and return every frame currently queued at the graph sinks.
    pub fn drain(&mut self) -> Vec<Frame> {
        self.output_queue.drain(..).collect()
    }

    /// Flush every filter at end of stream and route the tail frames to the
    /// graph sinks. Returns the number of frames emitted by the filters.
    ///
    /// FFmpeg's `activate()` pushes delayed frames with `ff_filter_frame()`
    /// once the upstream link signals EOF. This graph has no scheduler, so
    /// [`Filter::flush`] is the equivalent hook and [`Self::close`] drives it.
    /// A filter that delays frames (e.g. `fps`) emits its tail here; filters
    /// with no buffered tail return an empty vec through the default impl.
    pub fn flush(&mut self) -> Result<usize> {
        let mut tails = Vec::new();
        for (id, node) in self.nodes.iter_mut().enumerate() {
            let frames = node.filter.flush()?;
            if !frames.is_empty() {
                tails.push((id, frames));
            }
        }
        let mut emitted = 0;
        for (id, frames) in tails {
            emitted += frames.len();
            self.route_outputs(id, frames);
        }
        Ok(emitted)
    }

    /// Flush one node, routing its tail frames to the graph sinks.
    pub fn flush_node(&mut self, node: NodeId) -> Result<usize> {
        let frames = self
            .nodes
            .get_mut(node)
            .ok_or(Error::InvalidArgument)?
            .filter
            .flush()?;
        let emitted = frames.len();
        self.route_outputs(node, frames);
        Ok(emitted)
    }

    /// Signal end of input: run once more, drain filter tails with
    /// [`Self::flush`], then [`Graph::pull`] reports `Error::Eof` when the
    /// output queue is empty.
    pub fn close(&mut self) -> Result<()> {
        self.run()?;
        self.flush()?;
        // Tail frames are pushed onto the same links as regular output, so
        // downstream filters must see them once more before the graph is EOF.
        self.run()?;
        self.eof = true;
        Ok(())
    }

    pub fn is_eof(&self) -> bool {
        self.eof
    }
}

/// Media type of a frame, matching the frame data variant.
fn media_type_of(frame: &Frame) -> MediaType {
    if frame.is_video() {
        MediaType::Video
    } else {
        MediaType::Audio
    }
}

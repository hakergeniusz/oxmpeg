use oxmpeg_core::channel_layout::{Channel, ChannelLayout, ChannelOrder};
use symphonia::core::audio::{ChannelLabel, Channels, Position};

/// Convert a oxmpeg ChannelLayout back to symphonia Channels.
///
/// This is the reverse of `channels_to_layout`. Used when creating a
/// symphonia decoder from oxmpeg codec parameters.
pub fn layout_to_channels(layout: &ChannelLayout) -> Channels {
    let mapping: &[(Channel, Position)] = &[
        (Channel::FrontLeft, Position::FRONT_LEFT),
        (Channel::FrontRight, Position::FRONT_RIGHT),
        (Channel::FrontCenter, Position::FRONT_CENTER),
        (Channel::LowFrequency, Position::LFE1),
        (Channel::BackLeft, Position::REAR_LEFT),
        (Channel::BackRight, Position::REAR_RIGHT),
        (Channel::FrontLeftOfCenter, Position::FRONT_LEFT_CENTER),
        (Channel::FrontRightOfCenter, Position::FRONT_RIGHT_CENTER),
        (Channel::BackCenter, Position::REAR_CENTER),
        (Channel::SideLeft, Position::SIDE_LEFT),
        (Channel::SideRight, Position::SIDE_RIGHT),
        (Channel::TopCenter, Position::TOP_CENTER),
        (Channel::TopFrontLeft, Position::TOP_FRONT_LEFT),
        (Channel::TopFrontCenter, Position::TOP_FRONT_CENTER),
        (Channel::TopFrontRight, Position::TOP_FRONT_RIGHT),
        (Channel::TopBackLeft, Position::TOP_REAR_LEFT),
        (Channel::TopBackCenter, Position::TOP_REAR_CENTER),
        (Channel::TopBackRight, Position::TOP_REAR_RIGHT),
        (Channel::LowFrequency2, Position::LFE2),
    ];

    let mut positions = Position::empty();
    for ch in &layout.channels {
        for &(oxmpeg_ch, sym_pos) in mapping {
            if *ch == oxmpeg_ch {
                positions |= sym_pos;
                break;
            }
        }
    }

    // Fallback: if no channels matched but we know the count, use front channels
    if positions.is_empty() {
        match layout.nb_channels {
            1 => positions = Position::FRONT_LEFT,
            2 => positions = Position::FRONT_LEFT | Position::FRONT_RIGHT,
            _ => {}
        }
    }

    if positions.is_empty() {
        Channels::None
    } else {
        Channels::Positioned(positions)
    }
}

/// Convert symphonia Channels to a oxmpeg ChannelLayout.
///
/// Symphonia uses FRONT_LEFT as a placeholder for formats that don't carry
/// explicit channel mapping (e.g. basic WAV without WAVEFORMATEXTENSIBLE).
/// We detect the common mono/stereo cases and return the standard FFmpeg
/// layouts so that framecrc output matches.
pub fn channels_to_layout(channels: &Channels, count: usize) -> ChannelLayout {
    match channels {
        Channels::Positioned(positions) => positioned_to_layout(*positions, count),
        Channels::Custom(labels) => {
            let mut positions = Position::empty();
            for label in labels.iter() {
                if let ChannelLabel::Positioned(pos) = label {
                    positions |= *pos;
                }
            }
            positioned_to_layout(positions, count)
        }
        _ => ChannelLayout::unspec(count as i32),
    }
}

fn positioned_to_layout(positions: Position, count: usize) -> ChannelLayout {
    // Handle common cases where symphonia uses placeholder channels:
    // mono WAV reports FRONT_LEFT with count=1, stereo reports FL+FR with count=2.
    // Map these to the standard FFmpeg layouts (mono=FC, stereo=FL+FR).
    if count == 1 && positions == Position::FRONT_LEFT {
        return ChannelLayout::mono();
    }
    if count == 2 && positions == (Position::FRONT_LEFT | Position::FRONT_RIGHT) {
        return ChannelLayout::stereo();
    }

    let mut layout_channels = Vec::new();

    // Map symphonia channel positions to oxmpeg Channel enum.
    // The order matches FFmpeg's native channel order (ascending bit positions).
    let mapping: &[(Position, Channel)] = &[
        (Position::FRONT_LEFT, Channel::FrontLeft),
        (Position::FRONT_RIGHT, Channel::FrontRight),
        (Position::FRONT_CENTER, Channel::FrontCenter),
        (Position::LFE1, Channel::LowFrequency),
        (Position::REAR_LEFT, Channel::BackLeft),
        (Position::REAR_RIGHT, Channel::BackRight),
        (Position::FRONT_LEFT_CENTER, Channel::FrontLeftOfCenter),
        (Position::FRONT_RIGHT_CENTER, Channel::FrontRightOfCenter),
        (Position::REAR_CENTER, Channel::BackCenter),
        (Position::SIDE_LEFT, Channel::SideLeft),
        (Position::SIDE_RIGHT, Channel::SideRight),
        (Position::TOP_CENTER, Channel::TopCenter),
        (Position::TOP_FRONT_LEFT, Channel::TopFrontLeft),
        (Position::TOP_FRONT_CENTER, Channel::TopFrontCenter),
        (Position::TOP_FRONT_RIGHT, Channel::TopFrontRight),
        (Position::TOP_REAR_LEFT, Channel::TopBackLeft),
        (Position::TOP_REAR_CENTER, Channel::TopBackCenter),
        (Position::TOP_REAR_RIGHT, Channel::TopBackRight),
        (Position::LFE2, Channel::LowFrequency2),
    ];

    for &(pos, channel) in mapping {
        if positions.contains(pos) {
            layout_channels.push(channel);
        }
    }

    if layout_channels.is_empty() {
        ChannelLayout::unspec(count as i32)
    } else {
        ChannelLayout {
            order: ChannelOrder::Native,
            nb_channels: layout_channels.len() as i32,
            channels: layout_channels,
        }
    }
}
